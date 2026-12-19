//! Offline SenseVoice Small audio frontend.
use anyhow::{Context, Result, ensure};
use std::{ops::Range, path::Path};

mod features;
mod resample;
pub use features::{Frontend, padded};
pub use resample::resample;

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
    let count = wav.len() as usize;
    ensure!(count.is_multiple_of(channels), "partial WAV frame");
    // Let hound validate the container width (including extensible WAV)
    // on the first sample before decoding little-endian blocks directly.
    let mut samples = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => {
            let first = wav.samples::<f32>().next().context("empty PCM")??;
            read_blocks(wav.into_inner(), count, channels, first, f32::from_le_bytes)?
        }
        (hound::SampleFormat::Int, 16) => {
            let first = wav.samples::<i16>().next().context("empty PCM")??;
            read_blocks(
                wav.into_inner(),
                count,
                channels,
                first as f32 / 32768.,
                |b| i16::from_le_bytes(b) as f32 / 32768.,
            )?
        }
        _ => anyhow::bail!("expected i16 or f32 WAV, got {spec:?}"),
    };
    // Stereo is mixed while reading. Larger channel counts can span blocks.
    if channels > 2 {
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

fn read_blocks<const WIDTH: usize>(
    mut reader: impl std::io::Read,
    count: usize,
    channels: usize,
    first: f32,
    decode: impl Fn([u8; WIDTH]) -> f32,
) -> Result<Vec<f32>> {
    let stereo = channels == 2;
    let count = if stereo { count / 2 } else { count };
    let mut samples = Vec::with_capacity(count.min(RATE * 60));
    if stereo {
        let mut second = [0; WIDTH];
        reader.read_exact(&mut second)?;
        samples.push((first + decode(second)) * 0.5);
    } else {
        samples.push(first);
    }
    let mut bytes = [0; 16384];
    let stride = if stereo { 2 * WIDTH } else { WIDTH };
    while samples.len() < count {
        let n = (count - samples.len()).min(bytes.len() / stride);
        let data = &mut bytes[..stride * n];
        reader.read_exact(data)?;
        let words = data.as_chunks::<WIDTH>().0;
        if stereo {
            samples.extend(
                words
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[l, r]| (decode(l) + decode(r)) * 0.5),
            );
        } else {
            samples.extend(words.iter().copied().map(&decode));
        }
    }
    Ok(samples)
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
    fn float_stereo_blocks() -> Result<()> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 2,
                sample_rate: RATE as u32,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        let mut expected = Vec::new();
        for i in 0..4100 {
            let left = (i % 37) as f32 / 37.;
            let right = -(i % 83) as f32 / 83.;
            writer.write_sample(left)?;
            writer.write_sample(right)?;
            expected.push((left + right) / 2.);
        }
        writer.finalize()?;
        let mut data = bytes.into_inner();
        assert_eq!(read(hound::WavReader::new(&data[..])?)?, expected);
        let last = data.len() - 4;
        assert!(read(hound::WavReader::new(&data[..last])?).is_err());
        data[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(read(hound::WavReader::new(&data[..])?).is_err());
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
