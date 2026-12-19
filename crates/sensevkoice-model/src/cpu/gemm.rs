//! Projections use 16-column panels, contiguous in K. A worker owns complete
//! panels, including all their rows. Short utterances can fill the whole pool.
use rayon::prelude::*;

const N: usize = 16;
const SLAB: usize = 2048;
const FFN: usize = 2048;

pub(super) struct Projection {
    k: usize,
    n: usize,
    panels: Vec<f32>,
    padding: usize,
    bias: Vec<f32>,
}

impl Projection {
    pub(super) fn pack(k: usize, weights: &[f32], mut bias: Vec<f32>) -> Self {
        let n = bias.len();
        assert_eq!(weights.len(), n * k);
        let padded = n.next_multiple_of(N);
        bias.resize(padded, 0.);
        let mut panels = vec![0f32; k * padded + N - 1];
        // Each K step reads a whole cache line. Alignment matters especially
        // for the non-contiguous reads of the sparse FFN down projection.
        let padding = panels.as_ptr().align_offset(64);
        // Revisit at most 32 input rows at a time. A full-depth column
        // walk otherwise causes repeated TLB misses for the 2048-wide FFN.
        for (tile, rows) in weights.chunks(32 * n).enumerate() {
            let row0 = tile * 32;
            for (index, panel) in panels[padding..].chunks_exact_mut(k * N).enumerate() {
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
        Self {
            k,
            n,
            panels,
            bias,
            padding,
        }
    }

    fn panels(&self) -> &[f32] {
        &self.panels[self.padding..][..self.k * self.bias.len()]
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

    // The second FFN projection consumes a ReLU output. All-zero input
    // channels across a register tile can be skipped because weights are
    // finite. Keep the original K order, bias rounding and residual add.
    pub(super) fn add_down(&self, x: &[f32], state: &mut [f32], scratch: &mut [f32]) {
        let m = x.len() / FFN;
        let (packed, tmp) = scratch.split_at_mut(state.len());
        self.down_product(x, packed, tmp);
        state
            .par_chunks_exact_mut(512)
            .enumerate()
            .for_each(|(r, row)| {
                for (cols, panel) in row
                    .as_chunks_mut::<N>()
                    .0
                    .iter_mut()
                    .zip(packed.chunks_exact(m * N))
                {
                    let add = &panel[r * N..(r + 1) * N];
                    for j in 0..N {
                        cols[j] += add[j];
                    }
                }
            });
    }

    fn down_product(&self, x: &[f32], output: &mut [f32], _tmp: &mut [f32]) {
        let m = x.len() / FFN;
        assert_eq!((self.k, self.n), (FFN, 512));
        assert_eq!(x.len(), m * FFN);
        assert_eq!(output.len(), m * 512);

        // Retain the existing 12-row wide kernel on AVX-512 machines.
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && !is_x86_feature_detected!("avx512f")
        {
            // Reuse the spare portion of the QKV buffer. Each list starts
            // with its length and has room for every channel, even when dense.
            let indices = &mut bytemuck::cast_slice_mut::<f32, u16>(_tmp)
                .as_chunks_mut::<INDEX_SIZE>()
                .0[..m.div_ceil(AVX_ROWS)];
            indices
                .par_iter_mut()
                .zip(x.par_chunks(AVX_ROWS * FFN))
                .for_each(|(index, rows)| {
                    // SAFETY: down_product checked AVX2 and the rows are complete.
                    unsafe { active(rows, index) }
                });
            output
                .par_chunks_exact_mut(m * N)
                .zip(self.panels().par_chunks_exact(FFN * N))
                .zip(self.bias.par_chunks_exact(N))
                .for_each(|((dst, w), bias)| {
                    // SAFETY: down_product checked ISA and shapes. active emits
                    // only valid channel indices for each block of rows.
                    unsafe { avx_sparse(x, w, bias, dst, FFN, indices) };
                });
            return;
        }
        self.multiply(x, 0, output);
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
                let w = &self.panels()[offset * self.k..(offset + N) * self.k];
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
    ($name:ident, $isa:literal, $mr:expr, $lanes:literal,
     $load:ident, $store:ident, $splat:ident, $add:ident, $fma:ident $(, $indices:ident)?) => {
        #[target_feature(enable=$isa)]
        unsafe fn $name(x: &[f32], w: &[f32], bias: &[f32], dst: &mut [f32], k: usize
            $(, $indices: &[[u16; INDEX_SIZE]])?) {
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
                    let channels = 0..k;
                    $(
                        let list = &$indices[base / MR];
                        let channels = channels.take(list[0] as usize).map(|i| list[i + 1] as usize);
                    )?
                    for p in channels {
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
const AVX_ROWS: usize = 6;
#[cfg(target_arch = "x86_64")]
const INDEX_SIZE: usize = FFN + 1;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn active(x: &[f32], index: &mut [u16; INDEX_SIZE]) {
    let rows = x.as_chunks::<FFN>().0;
    let a: [_; AVX_ROWS] = std::array::from_fn(|i| rows[i.min(rows.len() - 1)].as_ptr());
    let mut len = 0;
    for p in (0..FFN).step_by(8) {
        let mut nonzero = _mm256_setzero_ps();
        for row in &a {
            // SAFETY: p + 8 <= FFN even in the final vector.
            nonzero = _mm256_or_ps(nonzero, unsafe { _mm256_loadu_ps(row.add(p)) });
        }
        // Ignore either sign of zero. Compare bits so a subnormal
        // activation still counts as nonzero even with DAZ enabled.
        let magnitude = _mm256_slli_epi32::<1>(_mm256_castps_si256(nonzero));
        let zero = _mm256_cmpeq_epi32(magnitude, _mm256_setzero_si256());
        let mut bits = _mm256_movemask_ps(_mm256_castsi256_ps(zero)) as u32 ^ 0xff;
        while bits != 0 {
            len += 1;
            index[len] = (p + bits.trailing_zeros() as usize) as u16;
            bits &= bits - 1;
        }
    }
    index[0] = len as u16;
}

#[cfg(target_arch = "x86_64")]
microkernel!(
    avx,
    "avx2,fma",
    AVX_ROWS,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps
);
#[cfg(target_arch = "x86_64")]
microkernel!(
    avx_sparse,
    "avx2,fma",
    AVX_ROWS,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps,
    indices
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
    fn ffn_down_matches_dense_with_residual() {
        let sample = |i: usize| ((i * 173 % 257) as f32 - 128.) / 123.;
        let weights: Vec<_> = (0..FFN * 512).map(sample).collect();
        let proj = Projection::pack(FFN, &weights, (0..512).map(sample).collect());
        assert_eq!(proj.panels().as_ptr().align_offset(64), 0);
        let mut scratch = vec![f32::NAN; 19 * FFN];
        // An empty tile, a full tile, distinct nonzeros in every row, and
        // a partial final tile. Reuse the workspace at several lengths.
        for m in [19, 1, 12, 5] {
            let mut x = vec![-0.; m * FFN];
            for (i, row) in x.as_chunks_mut::<FFN>().0.iter_mut().enumerate() {
                match i {
                    0..=5 => {}
                    6..=11 => row.fill(0.123),
                    _ => {
                        row[0] = 0.75;
                        row[FFN - 1] = 0.03;
                        row[i * 93] = 0.95;
                        row[i * 93 + 1] = 0.1;
                    }
                }
            }
            let mut dense = vec![0.; m * 512];
            proj.apply(&x, &mut dense, &mut Vec::new());
            let mut state: Vec<_> = (0..m * 512).map(sample).collect();
            for (v, &residual) in dense.iter_mut().zip(&state) {
                *v += residual;
            }
            proj.add_down(&x, &mut state, &mut scratch[..m * FFN]);
            assert_eq!(state, dense);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn active_channels_keep_subnormals_and_ignore_signed_zero() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = vec![-0.; 3 * FFN];
        x[FFN - 1] = 1.;
        x[FFN + 1] = f32::from_bits(1);
        x[2 * FFN] = 2.;
        x[2 * FFN + 1] = f32::from_bits(2);
        let mut index = [0; INDEX_SIZE];
        // SAFETY: AVX2 was detected and the tile has three complete rows.
        unsafe { active(&x, &mut index) };
        assert_eq!(index[..4], [3, 0, 1, (FFN - 1) as u16]);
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
