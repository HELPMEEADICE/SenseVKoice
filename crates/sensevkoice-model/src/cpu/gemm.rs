//! Projections use 16-column panels, contiguous in K. A worker owns complete
//! panels, including all their rows. Short utterances can fill the whole pool.
use rayon::prelude::*;

const N: usize = 16;
const SLAB: usize = 2048;

pub(super) struct Projection {
    k: usize,
    n: usize,
    panels: Vec<f32>,
    bias: Vec<f32>,
}

impl Projection {
    pub(super) fn pack(k: usize, weights: &[f32], mut bias: Vec<f32>) -> Self {
        let n = bias.len();
        assert_eq!(weights.len(), n * k);
        let padded = n.next_multiple_of(N);
        bias.resize(padded, 0.);
        let mut panels = vec![0.; k * padded];
        // Revisit at most 32 input rows at a time. A full-depth column
        // walk otherwise causes repeated TLB misses for the 2048-wide FFN.
        for (tile, rows) in weights.chunks(32 * n).enumerate() {
            let row0 = tile * 32;
            for (index, panel) in panels.chunks_exact_mut(k * N).enumerate() {
                let col = index * N;
                for (row, dst) in rows
                    .chunks_exact(n)
                    .zip(panel[row0 * N..].as_chunks_mut::<N>().0)
                {
                    if col + N <= n {
                        dst.copy_from_slice(&row[col..col + N]);
                    } else {
                        dst[..n - col].copy_from_slice(&row[col..]);
                    }
                }
            }
        }
        Self { k, n, panels, bias }
    }

    pub(super) fn apply(&self, x: &[f32], y: &mut [f32], scratch: &mut Vec<f32>) {
        self.apply_with::<false>(x, y, scratch)
    }
    pub(super) fn apply_with<const RELU: bool>(
        &self,
        x: &[f32],
        y: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        let count = x.len() / self.k;
        assert_eq!(y.len(), count * self.n);
        for start in (0..self.bias.len()).step_by(SLAB) {
            let packed = self.slab(x, start, scratch);
            y.par_chunks_mut(self.n).enumerate().for_each(|(row, dst)| {
                let end = (start + SLAB).min(self.n);
                let (full, tail) = dst[start..end].as_chunks_mut::<N>();
                for (j, cols) in full.iter_mut().enumerate() {
                    let offset = (j * count + row) * N;
                    let src = &packed[offset..offset + N];
                    if RELU {
                        for i in 0..N {
                            cols[i] = src[i].max(0.);
                        }
                    } else {
                        cols.copy_from_slice(src);
                    }
                }
                if !tail.is_empty() {
                    let offset = (full.len() * count + row) * N;
                    for (i, d) in tail.iter_mut().enumerate() {
                        let v = packed[offset + i];
                        *d = if RELU { v.max(0.) } else { v };
                    }
                }
            });
        }
    }
    // The vocabulary projection is wider than the encoder FFN. Partition
    // it to reuse the same scratch even when requesting full logits.
    fn slab<'a>(&self, x: &[f32], start: usize, scratch: &'a mut Vec<f32>) -> &'a [f32] {
        let count = x.len() / self.k;
        let size = count * (self.bias.len() - start).min(SLAB);
        if scratch.len() < size {
            scratch.resize(size, 0.);
        }
        let packed = &mut scratch[..size];
        self.multiply(x, start, packed);
        packed
    }
    fn multiply(&self, x: &[f32], start: usize, output: &mut [f32]) {
        let m = x.len() / self.k;
        assert_eq!(m * self.k, x.len());
        let kernel = select();
        output
            .par_chunks_exact_mut(m * N)
            .enumerate()
            .for_each(|(j, dst)| {
                let offset = start + j * N;
                let w = &self.panels[offset * self.k..(offset + N) * self.k];
                let bias = &self.bias[offset..offset + N];
                // SAFETY: select checked the ISA. x, w, bias and dst contain
                // exactly m*k, k*N, N and m*N elements respectively.
                unsafe { kernel(x, w, bias, dst, self.k) };
            });
    }
}

type Kernel = unsafe fn(&[f32], &[f32], &[f32], &mut [f32], usize);

fn select() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return wide;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return avx;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return neon;
    }
    scalar
}

fn scalar(x: &[f32], w: &[f32], bias: &[f32], dst: &mut [f32], k: usize) {
    for (row, out) in x.chunks_exact(k).zip(dst.as_chunks_mut::<N>().0) {
        let mut acc = [0.; N];
        for (&v, weights) in row.iter().zip(w.as_chunks::<N>().0) {
            for i in 0..N {
                acc[i] += v * weights[i];
            }
        }
        for i in 0..N {
            out[i] = acc[i] + bias[i];
        }
    }
}

// Expand fixed register blocks for the host ISA. The partial last
// microtile repeats its last valid input row but stores only valid rows.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! microkernel {
    ($name:ident, $isa:literal, $mr:literal, $lanes:literal,
     $load:ident, $store:ident, $splat:ident, $add:ident, $fma:ident) => {
        #[target_feature(enable=$isa)]
        unsafe fn $name(x: &[f32], w: &[f32], bias: &[f32], dst: &mut [f32], k: usize) {
            const MR: usize = $mr;
            const L: usize = $lanes;
            const NR: usize = N / L;
            let m = x.len() / k;
            // SAFETY: caller checked shapes and ISA. Every vector access
            // stays inside a 16-wide panel; loads and stores are unaligned.
            unsafe {
                for base in (0..m).step_by(MR) {
                    let mut sums = [[$splat(0.); NR]; MR];
                    let mut a = [x.as_ptr(); MR];
                    for (r, p) in a.iter_mut().enumerate() {
                        *p = x.as_ptr().add((base + r).min(m - 1) * k);
                    }
                    for p in 0..k {
                        let mut b = [$splat(0.); NR];
                        for (j, v) in b.iter_mut().enumerate() {
                            *v = $load(w.as_ptr().add(p * N + j * L));
                        }
                        for r in 0..MR {
                            let v = $splat(*a[r].add(p));
                            for j in 0..NR {
                                sums[r][j] = $fma(v, b[j], sums[r][j]);
                            }
                        }
                    }
                    for (r, row) in sums.iter().enumerate().take(m - base) {
                        for (j, &v) in row.iter().enumerate() {
                            let sum = $add(v, $load(bias.as_ptr().add(j * L)));
                            $store(dst.as_mut_ptr().add((base + r) * N + j * L), sum);
                        }
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
microkernel!(
    avx,
    "avx2,fma",
    6,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps
);
#[cfg(target_arch = "x86_64")]
microkernel!(
    wide,
    "avx512f",
    12,
    16,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps,
    _mm512_add_ps,
    _mm512_fmadd_ps
);

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn madd(x: float32x4_t, y: float32x4_t, z: float32x4_t) -> float32x4_t {
    vfmaq_f32(z, x, y)
}
#[cfg(target_arch = "aarch64")]
microkernel!(
    neon,
    "neon",
    6,
    4,
    vld1q_f32,
    vst1q_f32,
    vdupq_n_f32,
    vaddq_f32,
    madd
);

impl Projection {
    pub(super) fn bytes(&self) -> usize {
        (self.panels.len() + self.bias.len()) * 4
    }

    // Reduce independent vocabulary slabs to keep the normal prediction
    // workspace bounded even on long utterances. Ties favor the first ID.
    pub(super) fn ids(&self, x: &[f32], scratch: &mut Vec<f32>) -> anyhow::Result<Vec<usize>> {
        let m = x.len() / self.k;
        let mut best = vec![(f32::NEG_INFINITY, 0); m];

        for start in (0..self.bias.len()).step_by(SLAB) {
            let scratch = self.slab(x, start, scratch);
            best.par_iter_mut()
                .enumerate()
                .try_for_each(|(r, top)| -> anyhow::Result<()> {
                    let mut finite = true;
                    for (j, panel) in scratch.chunks_exact(m * N).enumerate() {
                        let offset = start + j * N;
                        let row = &panel[r * N..r * N + (self.n - offset).min(N)];
                        for (i, &v) in row.iter().enumerate() {
                            finite &= v.is_finite();
                            if v > top.0 {
                                *top = (v, offset + i);
                            }
                        }
                    }
                    anyhow::ensure!(finite, "nonfinite CTC logits");
                    Ok(())
                })?;
        }
        Ok(best.into_iter().map(|(_, id)| id).collect())
    }
}

// Each head packs K^T and V once, then uses the projection microkernel
// for both products. Retain only twelve score rows per active worker.
pub(super) fn attention(qkv: &[f32], dst: &mut [f32], work: &mut [f32]) {
    let t = qkv.len() / 1536;
    let padded = t.next_multiple_of(N);
    assert!(work.len() >= 512 * (2 * t + padded));
    let kernel = select();
    const M: usize = 12;
    let (heads, buf) = work.split_at_mut(t * 512);
    let stride = (padded + t) * 128;
    heads
        .par_chunks_exact_mut(t * 128)
        .zip(buf.par_chunks_exact_mut(stride))
        .enumerate()
        .for_each(|(head, (out, buf))| {
            let offset = head * 128;
            let (keys, values) = buf.split_at_mut(padded * 128);
            for (panel, frames) in keys
                .as_chunks_mut::<{ N * 128 }>()
                .0
                .iter_mut()
                .zip(qkv.chunks(N * 1536))
            {
                for (j, row) in frames.as_chunks::<1536>().0.iter().enumerate() {
                    for i in 0..128 {
                        panel[i * N + j] = row[512 + offset + i];
                    }
                }
            }
            for (j, panel) in values.chunks_exact_mut(N * t).enumerate() {
                let start = 1024 + offset + j * N;
                for (row, v) in qkv
                    .as_chunks::<1536>()
                    .0
                    .iter()
                    .zip(panel.as_chunks_mut::<N>().0)
                {
                    v.copy_from_slice(&row[start..start + N]);
                }
            }
            out.par_chunks_mut(M * 128).enumerate().for_each_init(
                || vec![0.; M * t],
                |score, (block, result)| {
                    let m = result.len() / 128;
                    let mut query = [0.; M * 128];
                    for (row, q) in qkv[block * M * 1536..]
                        .as_chunks::<1536>()
                        .0
                        .iter()
                        .zip(query.as_chunks_mut::<128>().0)
                    {
                        for i in 0..128 {
                            q[i] = row[offset + i] * 128f32.sqrt().recip();
                        }
                    }
                    let mut tile = [0.; M * N];
                    let score = &mut score[..m * t];
                    for (j, w) in keys.as_chunks::<{ N * 128 }>().0.iter().enumerate() {
                        // SAFETY: kernel selected for this CPU. Dimensions are
                        // [m,128] * [128,N] -> [m,N], with m <= M.
                        unsafe {
                            kernel(&query[..m * 128], w, &[0.; N], &mut tile[..m * N], 128);
                        }
                        let len = (t - j * N).min(N);
                        for (row, v) in score.chunks_exact_mut(t).zip(tile.as_chunks::<N>().0) {
                            row[j * N..j * N + len].copy_from_slice(&v[..len]);
                        }
                    }
                    for row in score.chunks_exact_mut(t) {
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.;
                        for s in row.iter_mut() {
                            *s = (*s - max).exp();
                            sum += *s;
                        }
                        for s in row {
                            *s /= sum;
                        }
                    }
                    for (j, w) in values.chunks_exact(N * t).enumerate() {
                        // SAFETY: same ISA and tile bound, [m,t] * [t,N] -> [m,N].
                        unsafe {
                            kernel(score, w, &[0.; N], &mut tile[..m * N], t);
                        }
                        for (row, v) in result
                            .as_chunks_mut::<128>()
                            .0
                            .iter_mut()
                            .zip(tile.as_chunks::<N>().0)
                        {
                            row[j * N..j * N + N].copy_from_slice(v);
                        }
                    }
                },
            );
        });
    for (head, data) in heads.chunks_exact(t * 128).enumerate() {
        for (row, v) in dst
            .as_chunks_mut::<512>()
            .0
            .iter_mut()
            .zip(data.as_chunks::<128>().0)
        {
            row[head * 128..head * 128 + 128].copy_from_slice(v);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panels_and_tails() {
        for (m, k, n) in [(1, 3, 5), (11, 33, 32), (13, 5, 2063), (6, 560, 1536)] {
            let sample = |i: usize| ((i * 13 % 17) as f32 - 8.) / 16.;
            let x: Vec<_> = (0..m * k).map(sample).collect();
            let weights: Vec<_> = (0..n * k).map(sample).collect();
            let bias: Vec<_> = (0..n).map(sample).collect();
            let p = Projection::pack(k, &weights, bias.clone());
            let mut y = vec![0.; m * n];
            let mut buf = Vec::new();
            p.apply(&x, &mut y, &mut buf);
            let ids = p.ids(&x, &mut buf).unwrap();
            for (r, row) in y.chunks(n).enumerate() {
                let mut top = 0;
                for (i, &v) in row.iter().enumerate() {
                    let s = (0..k)
                        .map(|j| x[r * k + j] * weights[j * n + i])
                        .sum::<f32>()
                        + bias[i];
                    assert_eq!(v, s);
                    if s > row[top] {
                        top = i;
                    }
                }
                assert_eq!(ids[r], top);
            }
        }
    }

    #[test]
    fn attention_partial_tiles() {
        for t in [1usize, 5, 12, 16, 49] {
            let mut qkv = vec![0.; t * 1536];
            for (r, row) in qkv.as_chunks_mut::<1536>().0.iter_mut().enumerate() {
                for h in 0..4 {
                    row[h * 128] = 128f32.sqrt();
                    row[512 + h * 128] = (r * (h + 1)) as f32;
                    row[1024 + h * 128..1024 + (h + 1) * 128].fill((r + h) as f32);
                }
            }
            let mut result = vec![0.; t * 512];
            let mut work = vec![f32::NAN; 512 * (2 * t + t.next_multiple_of(16))];
            attention(&qkv, &mut result, &mut work);
            for (i, row) in result.as_chunks::<128>().0.iter().enumerate() {
                let h = i % 4;
                let p = |r: usize| (-(((t - 1 - r) * (h + 1)) as f32)).exp();
                let expected =
                    (0..t).map(|r| p(r) * (r + h) as f32).sum::<f32>() / (0..t).map(p).sum::<f32>();
                assert!(row.iter().all(|&v| (v - expected).abs() < 1e-4));
            }
        }
    }

    #[test]
    fn ctc_ignores_padding_preserves_first_tie_and_rejects_nan() {
        let n = 25055;
        let mut bias = vec![-2.; n];
        bias[7] = -1.;
        bias[SLAB + 1] = -1.;
        let mut weights = vec![0.; n];
        weights[n - 1] = 3.;
        let proj = Projection::pack(1, &weights, bias);
        let mut scratch = Vec::new();
        assert_eq!(proj.ids(&[0., 1.], &mut scratch).unwrap(), [7, n - 1]);
        let mut out = vec![0.; n * 2];
        proj.apply(&[0., 1.], &mut out, &mut scratch);
        assert_eq!(out[n - 1], -2.);
        assert_eq!(out[2 * n - 1], 1.);
        assert_eq!(scratch.len(), SLAB * 2);
        assert!(proj.ids(&[f32::NAN], &mut scratch).is_err());
    }
}
