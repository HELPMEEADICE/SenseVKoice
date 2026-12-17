//! Projections use 16-column panels, contiguous in K. A worker owns complete
//! panels, including all their rows. Short utterances can fill the whole pool.
use rayon::prelude::*;

const N: usize = 16;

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
        // Read several adjacent columns before jumping to the next input
        // row, avoiding one cache miss per scalar or a second model copy.
        for (i, rows) in weights.chunks(n * 32).enumerate() {
            for (j, panel) in panels.chunks_exact_mut(k * N).enumerate() {
                let width = (n - j * N).min(N);
                for (row, dst) in rows
                    .chunks_exact(n)
                    .zip(panel[i * 32 * N..].chunks_exact_mut(N))
                {
                    dst[..width].copy_from_slice(&row[j * N..j * N + width]);
                }
            }
        }
        Self { k, n, panels, bias }
    }

    pub(super) fn apply(&self, x: &[f32], y: &mut [f32], scratch: &mut Vec<f32>) {
        let m = x.len() / self.k;
        assert_eq!(y.len(), m * self.n);
        scratch.resize(m * self.bias.len(), 0.);
        self.multiply(x, 0, scratch);
        y.par_chunks_mut(self.n).enumerate().for_each(|(row, dst)| {
            for (j, cols) in dst.chunks_mut(N).enumerate() {
                let offset = (j * m + row) * N;
                cols.copy_from_slice(&scratch[offset..offset + cols.len()]);
            }
        });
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
    for (row, out) in x.chunks_exact(k).zip(dst.chunks_exact_mut(N)) {
        let mut acc = [0.; N];
        for (&v, weights) in row.iter().zip(w.chunks_exact(N)) {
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
        const SLAB: usize = 2048;
        for start in (0..self.bias.len()).step_by(SLAB) {
            let width = (self.bias.len() - start).min(SLAB);
            scratch.resize(m * width, 0.);
            self.multiply(x, start, scratch);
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
}
