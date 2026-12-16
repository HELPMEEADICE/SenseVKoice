//! Offline SenseVoice Small audio frontend.
use anyhow::{Context, Result, ensure};
use std::{f64::consts::PI, ops::Range, path::Path};

mod features;
pub use features::{Frontend, padded};

pub const RATE: usize = 16000;

pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let wav =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    read(wav)
}

fn read<R: std::io::Read>(mut wav: hound::WavReader<R>) -> Result<Vec<f32>> {
    let spec = wav.spec();
    let channels = spec.channels as usize;
    ensure!(channels > 0, "no WAV channels");
    let mut samples = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => {
            wav.samples::<f32>().collect::<hound::Result<Vec<_>>>()?
        }
        (hound::SampleFormat::Int, 16) => {
            // Have hound check the container width (including extensible WAV)
            // before decoding the remaining little-endian PCM in bulk.
            let count = wav.len() as usize;
            let first = wav.samples::<i16>().next().context("empty PCM")??;
            let mut reader = wav.into_inner();
            let mut samples = Vec::with_capacity(count.min(RATE * 60));
            samples.push(first as f32 / 32768.);
            let mut bytes = [0; 16384];
            while samples.len() < count {
                let n = (count - samples.len()).min(bytes.len() / 2);
                let data = &mut bytes[..2 * n];
                reader.read_exact(data)?;
                samples.extend(
                    data.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| i16::from_le_bytes(b) as f32 / 32768.),
                );
            }
            samples
        }
        _ => anyhow::bail!("expected i16 or f32 WAV, got {spec:?}"),
    };
    ensure!(samples.len().is_multiple_of(channels), "partial WAV frame");
    if channels > 1 {
        let n = samples.len() / channels;
        for i in 0..n {
            samples[i] = samples[i * channels..(i + 1) * channels]
                .iter()
                .sum::<f32>()
                / channels as f32;
        }
        samples.truncate(n);
    }
    if spec.sample_rate == RATE as u32 {
        validate(&samples)?;
        return Ok(samples);
    }
    resample(&samples, spec.sample_rate)
}

fn validate(pcm: &[f32]) -> Result<()> {
    ensure!(
        // Ordered comparison rejects NaN and infinity. A non-short-circuit
        // reduction lets the compiler check several samples at once.
        !pcm.is_empty() && pcm.iter().fold(true, |ok, x| ok & (x.abs() < 1e10)),
        "empty or invalid PCM"
    );
    Ok(())
}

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
    let scale = (RATE as f64 / rate as f64).min(1.);
    let radius = (32. / scale).ceil() as isize;
    let mut phases = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let center = (i * rate / RATE) as isize;
        let phase = i * rate % RATE;
        let taps = phases.entry(phase).or_insert_with(|| {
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
        });
        let start = center + 1 - radius;
        let lo = start.max(0) as usize;
        let hi = samples.len().min((center + radius + 1) as usize);
        let skip = (lo as isize - start) as usize;
        out.push(
            samples[lo..hi]
                .iter()
                .zip(&taps[skip..])
                .map(|(x, w)| x * w)
                .sum(),
        );
    }
    Ok(out)
}

/// Return ordered, non-overlapping sample ranges of speech at 16 kHz.
pub trait Vad: Send + Sync {
    fn speech_ranges(&self, samples: &[f32]) -> Result<Vec<Range<usize>>>;
}

/// Split each speech region near a low-energy boundary within the last
/// second of each maximum-length chunk. Without a VAD, no samples are lost.
pub fn segments(
    samples: &[f32],
    max_samples: usize,
    vad: Option<&dyn Vad>,
) -> Result<Vec<Range<usize>>> {
    validate(samples)?;
    ensure!(max_samples > 0, "zero chunk length");
    let regions = match vad {
        Some(v) => v.speech_ranges(samples)?,
        None => std::iter::once(0..samples.len()).collect(),
    };
    let mut previous = 0;
    let mut ranges = Vec::new();
    for region in regions {
        ensure!(
            !region.is_empty() && region.end <= samples.len() && region.start >= previous,
            "invalid VAD bounds"
        );
        previous = region.end;
        let mut start = region.start;
        while region.end - start > max_samples {
            let limit = start + max_samples;
            let mut split = limit;
            let mut best = f32::INFINITY;
            if max_samples >= 640 {
                for pos in (limit - (max_samples / 4).min(RATE)..=limit)
                    .rev()
                    .step_by(160)
                {
                    let energy = samples[pos - 160..pos].iter().map(|v| v * v).sum::<f32>();
                    if energy < best {
                        best = energy;
                        split = pos;
                    }
                }
            }
            ranges.push(start..split);
            start = split;
        }
        ranges.push(start..region.end);
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pcm16_block_boundary_and_truncation() -> Result<()> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 1,
                sample_rate: RATE as u32,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        let mut expected = Vec::new();
        for i in 0..8200 {
            let sample = (i * 71) as i16;
            writer.write_sample(sample)?;
            expected.push(sample as f32 / 32768.);
        }
        writer.finalize()?;
        let data = bytes.into_inner();
        assert_eq!(read(hound::WavReader::new(&data[..])?)?, expected);
        assert!(read(hound::WavReader::new(&data[..data.len() - 1])?).is_err());
        Ok(())
    }
    #[test]
    fn stereo() -> Result<()> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 2,
                sample_rate: 16000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for v in [i16::MIN, 0, 16384, 16384] {
            writer.write_sample(v)?;
        }
        writer.finalize()?;
        bytes.set_position(0);
        assert_eq!(read(hound::WavReader::new(bytes)?)?, [-0.5, 0.5]);
        Ok(())
    }
    #[test]
    fn float_wav() -> Result<()> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 1,
                sample_rate: 16000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        writer.write_sample(-0.5f32)?;
        writer.finalize()?;
        bytes.set_position(0);
        assert_eq!(read(hound::WavReader::new(bytes)?)?, [-0.5]);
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
    #[test]
    fn long_audio() -> Result<()> {
        let mut pcm = vec![1.; RATE * 120];
        pcm[RATE * 9..RATE * 9 + 320].fill(0.);
        let parts = segments(&pcm, RATE * 10, None)?;
        assert_eq!(parts[0].end, RATE * 9 + 320);
        assert_eq!(parts.iter().map(|p| p.len()).sum::<usize>(), pcm.len());
        assert!(parts.iter().all(|p| p.len() <= RATE * 10));
        Ok(())
    }
}
