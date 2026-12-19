use super::{Context, RATE, Result, ensure, validate};
use std::f64::consts::PI;

/// Mono PCM to 16 kHz, Blackman-windowed sinc with cached fractional phases.
/// Center-aligned with zero extension, so there is no filter delay.
pub fn resample(samples: &[f32], rate: u32) -> Result<Vec<f32>> {
    validate(samples)?;
    ensure!(
        (1000..=384000).contains(&rate),
        "unsupported sample rate {rate}"
    );
    let rate = rate as usize;
    if rate == RATE {
        return Ok(samples.to_vec());
    }
    let n = samples
        .len()
        .checked_mul(RATE)
        .context("PCM length overflow")?
        .div_ceil(rate);

    // The filters repeat as soon as the fractional offset returns to zero.
    // Store them in output order, stopping early for clips shorter than one cycle.
    let period = (1..n)
        .find(|&i| (i * rate).is_multiple_of(RATE))
        .unwrap_or(n);
    let scale = (RATE as f64 / rate as f64).min(1.);
    let radius = (32. / scale).ceil() as usize;
    let filters: Vec<_> = (0..period)
        .map(|i| taps(i * rate % RATE, scale, radius))
        .collect();
    let mut out = vec![0.; n];

    // Only pack windows wholly inside the signal. The same scalar path
    // handles both clipped edges, short clips and the final partial block.
    let first = ((radius - 1) * RATE).div_ceil(rate).min(n);
    let end = (samples.len().saturating_sub(radius) * RATE).div_ceil(rate);
    let mut next = first;
    if end > first {
        let batch = Batch {
            samples,
            rate,
            first,
            filters: &filters,
        };
        next += batch.run(&mut out[first..end]);
    }
    for i in (0..first).chain(next..n) {
        let center = i * rate / RATE;
        let lo = (center + 1).saturating_sub(radius);
        let hi = samples.len().min(center + radius + 1);
        let skip = radius.saturating_sub(center + 1);
        out[i] = samples[lo..hi]
            .iter()
            .zip(&filters[i % period][skip..])
            .map(|(x, w)| x * w)
            .sum();
    }
    Ok(out)
}

fn taps(phase: usize, scale: f64, radius: usize) -> Vec<f32> {
    let radius = radius as isize;
    let mut weights: Vec<f32> = (1 - radius..=radius)
        .map(|j| {
            let offset = j as f64 - phase as f64 / RATE as f64;
            let angle = PI * offset / radius as f64;
            let window = 0.42 + 0.5 * angle.cos() + 0.08 * (2. * angle).cos();
            let x = PI * offset * scale * 0.95;
            (window * if x == 0. { 1. } else { x.sin() / x }) as f32
        })
        .collect();
    let sum = weights.iter().sum::<f32>();
    for w in &mut weights {
        *w /= sum;
    }
    weights
}

struct Batch<'a> {
    samples: &'a [f32],
    rate: usize,
    first: usize,
    filters: &'a [Vec<f32>],
}

impl Batch<'_> {
    fn run(&self, out: &mut [f32]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx") {
            #[target_feature(enable = "avx")]
            fn avx(batch: &Batch<'_>, out: &mut [f32]) -> usize {
                batch.blocks(out)
            }
            // SAFETY: checked AVX at runtime. No special alignment is required.
            return unsafe { avx(self, out) };
        }
        self.blocks(out)
    }
    // Each lane computes a different stretch of output. Since the stretches
    // contain whole phase cycles, adjacent lanes share a filter and are an
    // integer number of input samples apart. Transpose once per block, then
    // vectorize across outputs without changing any sample's summation order.
    #[inline(always)]
    fn blocks(&self, out: &mut [f32]) -> usize {
        let Self {
            samples,
            rate,
            first,
            filters,
        } = *self;
        const LANES: usize = 16;
        let period = filters.len();
        let width = filters[0].len();
        let start = |i| (first + i) * rate / RATE + 1 - width / 2;
        let mut packed = Vec::<[f32; LANES]>::new();
        let mut done = 0;
        // Bound scratch for unusual rates with long filter cycles. A 48 kHz
        // block needs about 30 KiB, independent of the full recording length.
        while period <= 512 && out.len() - done >= LANES * period {
            let rows = ((out.len() - done) / LANES / period).min((96 / period).max(1)) * period;
            let step = rows * rate / RATE;
            let lo = start(done);
            let hi = start(done + rows - 1) + width;
            packed.resize(hi - lo, [0.; LANES]);
            for lane in 0..LANES {
                let src = &samples[lo + step * lane..hi + step * lane];
                for (row, x) in packed.iter_mut().zip(src) {
                    row[lane] = *x;
                }
            }
            for i in done..done + rows {
                let mut sums = [-0.; LANES];
                let weights = &filters[(first + i) % period];
                for (row, &w) in packed[start(i) - lo..].iter().zip(weights) {
                    for j in 0..LANES {
                        sums[j] += row[j] * w;
                    }
                }
                for (lane, &x) in sums.iter().enumerate() {
                    out[i + rows * lane] = x;
                }
            }
            done += rows * LANES;
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_matches_scalar() -> Result<()> {
        // Exercise whole and fractional cycles, clipped edges, incomplete
        // batches, the scalar fallback for long cycles, and extreme ratios.
        for (rate, len) in [
            (48000, 1),
            (48000, 199),
            (48000, 10007),
            (44100, 16033),
            (24000, 3333),
            (8000, 1803),
            (1000, 200),
            (384000, 8201),
            (19997, 1103),
        ] {
            let pcm: Vec<_> = (0..len)
                .map(|i| ((i * 37 % 401) as f32 - 200.) / 201.)
                .collect();
            let actual = resample(&pcm, rate as u32)?;
            assert_eq!(actual.len(), (len * RATE).div_ceil(rate));
            let scale = (RATE as f64 / rate as f64).min(1.);
            let radius = (32. / scale).ceil() as isize;
            let mut phases = std::collections::HashMap::new();
            for (i, x) in actual.iter().enumerate() {
                let phase = i * rate % RATE;
                let weights = phases
                    .entry(phase)
                    .or_insert_with(|| taps(phase, scale, radius as usize));
                let start = (i * rate / RATE) as isize + 1 - radius;
                let expected = weights
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &w)| pcm.get((start + j as isize) as usize).map(|v| v * w))
                    .sum::<f32>();
                assert_eq!(x.to_bits(), expected.to_bits(), "rate={rate} i={i}");
            }
        }
        Ok(())
    }
    #[test]
    fn anti_alias() -> Result<()> {
        for (freq, expected) in [(1000., 1.), (12000., 0.)] {
            let src: Vec<_> = (0..4800)
                .map(|i| (2. * PI * i as f64 * freq / 48000.).sin() as f32)
                .collect();
            let y = resample(&src, 48000)?;
            assert_eq!(y.len(), 1600);
            let peak = y[100..1500].iter().map(|x| x.abs()).fold(0f32, f32::max);
            assert!((peak - expected).abs() < 0.001);
        }
        assert_eq!(resample(&[1.; 441], 44100)?.len(), 160);
        assert_eq!(resample(&[1.; 800], 8000)?.len(), 1600);
        assert!(resample(&[], 16000).is_err());
        assert!(resample(&[f32::NAN], 16000).is_err());
        Ok(())
    }
}
