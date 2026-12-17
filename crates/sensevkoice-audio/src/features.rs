use super::{Context, Path, Result, ensure, validate};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use sensevkoice_core::Features;
use std::{f32::consts::TAU, sync::Arc};

const WINDOW: usize = 400;
const FFT: usize = 512;
const BINS: usize = 80;
const DIM: usize = 7 * BINS;

/// Reusable immutable analysis plan and normalization statistics.
pub struct Frontend {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; WINDOW],
    filters: Vec<Vec<(usize, f32)>>,
    shift: Vec<f32>,
    scale: Vec<f32>,
}

impl Frontend {
    pub fn load(dir: &Path) -> Result<Self> {
        let stats = std::fs::read_to_string(dir.join("am.mvn")).context("reading am.mvn")?;
        let parse = |tag: &str| -> Result<Vec<f32>> {
            let mut lines = stats.lines().map(str::trim).filter(|s| !s.is_empty());
            lines
                .find(|l| l.split_whitespace().next() == Some(tag))
                .with_context(|| format!("missing {tag}"))?;
            let row = lines.next().context("missing CMVN row")?;
            let (_, rest) = row.split_once('[').context("invalid CMVN vector")?;
            let values = rest
                .strip_suffix(']')
                .context("unterminated CMVN vector")?
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<f32>, _>>()?;
            ensure!(
                values.len() == DIM && values.iter().all(|x| x.is_finite()),
                "invalid {tag} statistics"
            );
            Ok(values)
        };
        Ok(Self::new(parse("<AddShift>")?, parse("<Rescale>")?))
    }
    fn new(shift: Vec<f32>, scale: Vec<f32>) -> Self {
        let mel = |hz: f32| 1127. * (1. + hz / 700.).ln();
        let low = mel(20.);
        let step = (mel(8000.) - low) / (BINS + 1) as f32;
        let filters = (0..BINS)
            .map(|i| {
                let left = low + step * i as f32;
                let center = low + step * (i + 1) as f32;
                let right = low + step * (i + 2) as f32;
                (0..FFT / 2)
                    .filter_map(|k| {
                        let m = mel(k as f32 * 16000. / FFT as f32);
                        let w = ((m - left) / (center - left)).min((right - m) / (right - center));
                        (w > 0.).then_some((k, w))
                    })
                    .collect()
            })
            .collect();
        let window =
            std::array::from_fn(|i| 0.54 - 0.46 * (TAU * i as f32 / (WINDOW - 1) as f32).cos());
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window,
            filters,
            shift,
            scale,
        }
    }

    pub fn extract(&self, pcm: &[f32]) -> Result<Features> {
        let raw = self.fbank(pcm)?;
        let mut data = lfr(&raw);
        self.normalize(&mut data);
        Ok(Features {
            frames: data.len() / DIM,
            data,
        })
    }

    fn normalize(&self, data: &mut [f32]) {
        for frame in data.as_chunks_mut::<DIM>().0 {
            for ((x, b), s) in frame.iter_mut().zip(&self.shift).zip(&self.scale) {
                *x = (*x + b) * s;
            }
        }
    }

    fn fbank(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        validate(pcm)?;
        let mut short = [0.; WINDOW];
        let pcm = if pcm.len() < WINDOW {
            short[..pcm.len()].copy_from_slice(pcm);
            &short[..]
        } else {
            pcm
        };
        let frames = (pcm.len() - WINDOW) / 160 + 1;
        let mut out = vec![0.; frames * BINS];
        // Only borrow a caller's existing pool. Never initialize the global pool
        // for a standalone Frontend. Each worker keeps its own FFT scratch.
        if frames >= 128 && rayon::current_thread_index().is_some() {
            let block = frames.div_ceil(rayon::current_num_threads()).max(64);
            out.par_chunks_mut(block * BINS)
                .enumerate()
                .for_each(|(i, dst)| {
                    self.fbank_block(&pcm[i * block * 160..], dst);
                });
        } else {
            self.fbank_block(pcm, &mut out);
        }
        Ok(out)
    }

    fn fbank_block(&self, pcm: &[f32], out: &mut [f32]) {
        let mut fft = [Complex32::default(); FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        let mut sums = [0f32; 8];
        for (index, (frame, bins)) in pcm
            .windows(WINDOW)
            .step_by(160)
            .zip(out.as_chunks_mut::<BINS>().0)
            .enumerate()
        {
            // Overlap independent additions while preserving the original
            // sample order within each frame. Handle partial groups serially.
            const SPAN: usize = WINDOW + 7 * 160;
            let start = index / 8 * 8 * 160;
            let sum = if pcm.len() - start >= SPAN {
                if index % 8 == 0 {
                    let input = &pcm[start..][..SPAN];
                    sums.fill(0.);
                    for i in 0..WINDOW {
                        for j in 0..8 {
                            sums[j] += input[j * 160 + i];
                        }
                    }
                }
                sums[index % 8]
            } else {
                frame.iter().sum::<f32>()
            };
            let mean = sum / WINDOW as f32;
            let mut last = (frame[0] - mean) * 32768.;
            for (i, x) in frame.iter().enumerate() {
                let sample = (x - mean) * 32768.;
                fft[i] = Complex32::new((sample - 0.97 * last) * self.window[i], 0.);
                last = sample;
            }
            fft[WINDOW..].fill(Complex32::default());
            self.fft.process_with_scratch(&mut fft, &mut scratch);
            let power: [f32; FFT / 2] = std::array::from_fn(|k| fft[k].norm_sqr());
            for (bin, filter) in bins.iter_mut().zip(&self.filters) {
                let energy = filter.iter().map(|&(k, w)| power[k] * w).sum::<f32>();
                *bin = energy.max(f32::EPSILON).ln();
            }
        }
    }
}

fn lfr(raw: &[f32]) -> Vec<f32> {
    let count = raw.len() / BINS;
    let mut data = Vec::with_capacity(count.div_ceil(6) * DIM);
    for center in (0..count).step_by(6) {
        for j in center..center + 7 {
            let start = j.saturating_sub(3).min(count - 1) * BINS;
            data.extend_from_slice(&raw[start..start + BINS]);
        }
    }
    data
}

/// Pad one sequence for batching. True indicates a valid attention key.
/// The mask includes the four model query positions, which are not in data.
pub fn padded(features: &Features, frames: usize) -> Result<(Vec<f32>, Vec<bool>)> {
    ensure!(
        features.frames > 0
            && frames >= features.frames
            && features.frames.checked_mul(DIM) == Some(features.data.len()),
        "invalid feature shape"
    );
    let mut data = features.data.clone();
    data.resize(frames.checked_mul(DIM).context("shape overflow")?, 0.);
    let mut mask = vec![false; frames + 4];
    mask[..features.frames + 4].fill(true);
    Ok((data, mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_frames_match_individual_frames() {
        let f = Frontend::new(vec![0.; DIM], vec![1.; DIM]);
        let pcm: Vec<_> = (0..WINDOW + 18 * 160)
            .map(|i| ((i * 17 % 251) as f32 - 125.) / 127.)
            .collect();
        let mut grouped = vec![0.; 19 * BINS];
        f.fbank_block(&pcm, &mut grouped);
        for (frame, actual) in pcm
            .windows(WINDOW)
            .step_by(160)
            .zip(grouped.as_chunks::<BINS>().0)
        {
            let mut expected = [0.; BINS];
            f.fbank_block(frame, &mut expected);
            assert_eq!(actual, &expected);
        }
    }
    #[test]
    fn parallel_frames_match_serial() -> Result<()> {
        let f = Frontend::new(vec![0.; DIM], vec![1.; DIM]);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let pcm: Vec<f32> = (0..80000)
            .map(|i| ((i * 17 % 251) as f32 - 125.) / 127.)
            .collect();
        let mut expected = vec![0.; 498 * BINS];
        f.fbank_block(&pcm, &mut expected);
        assert_eq!(pool.install(|| f.fbank(&pcm))?, expected);
        Ok(())
    }
    #[test]
    fn silence_short_padding() -> Result<()> {
        let f = Frontend::new(vec![0.; DIM], vec![1.; DIM]);
        let x = f.extract(&[0.])?;
        assert_eq!(x.data, vec![f32::EPSILON.ln(); DIM]);
        let (p, m) = padded(&x, 3)?;
        assert_eq!(p.len(), 3 * DIM);
        assert_eq!(m, [true, true, true, true, true, false, false]);
        assert_eq!(f.extract(&[0.; 1360])?.frames, 2);
        assert!(f.extract(&[]).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "run tests/audio/reference.py first from workspace root"]
    fn parity() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let load = |name: &str| -> Result<Vec<f32>> {
            let bytes = std::fs::read(root.join("scratch/audio").join(format!("{name}.f32")))?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let compare = |name: &str, x: &[f32]| -> Result<()> {
            let reference = load(name)?;
            assert_eq!(x.len(), reference.len());
            let (mut max, mut sum, mut dot, mut norm1, mut norm2, mut abs) =
                (0f64, 0., 0., 0., 0., 0.);
            for (&a, b) in x.iter().zip(reference) {
                let (a, b) = (a as f64, b as f64);
                max = max.max((a - b).abs());
                sum += (a - b).abs();
                dot += a * b;
                norm1 += a * a;
                norm2 += b * b;
                abs += b.abs();
            }
            let mean = sum / x.len() as f64;
            println!(
                "{name}: max={max:e}, mean={mean:e}, relL1={:e}, cos={:.12}",
                sum / abs,
                dot / (norm1 * norm2).sqrt()
            );
            if name == "pcm" {
                assert!(dot / (norm1 * norm2).sqrt() > 0.999);
            } else {
                assert!(max < 0.001 && mean < 0.00001);
            }
            Ok(())
        };
        let f = Frontend::load(&root.join("models/sensevoice-small"))?;
        compare(
            "pcm",
            &crate::read_wav(&root.join("models/sensevoice-small/zh.wav"))?,
        )?;
        let raw = f.fbank(&load("pcm")?)?;
        compare("fbank", &raw)?;
        let mut data = lfr(&raw);
        compare("lfr", &data)?;
        f.normalize(&mut data);
        compare("cmvn", &data)
    }
}
