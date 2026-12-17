//! Local SenseVoice Small inference for files and PCM streams.
mod stream;
use anyhow::{Context, Result, ensure};
use sensevkoice_audio as audio;
pub use sensevkoice_backend::{Adapter, list_devices};
pub use sensevkoice_core::{Device, Language, Precision};
use sensevkoice_decoder as decoder;
use sensevkoice_model::Model;
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
pub use stream::{Stream, StreamEvent};

#[derive(Clone, Debug)]
pub struct RecognizerConfig {
    pub model_dir: PathBuf,
    pub device: Device,
    pub precision: Precision,
    pub language: Language,
    pub itn: bool,
    pub cpu_fallback: bool,
    /// Opt in to mixed INT8 projections on Intel FP16 Vulkan.
    pub intel_int8: bool,
    pub threads: usize,
    pub segment_seconds: usize,
}
impl Default for RecognizerConfig {
    fn default() -> Self {
        Self {
            model_dir: "models/sensevoice-small".into(),
            device: Device::Auto,
            precision: Precision::Fp32,
            language: Language::Auto,
            itn: true,
            cpu_fallback: true,
            intel_int8: false,
            threads: 4,
            segment_seconds: 30,
        }
    }
}
macro_rules! setter {
    ($name:ident,$t:ty) => {
        pub fn $name(mut self, value: $t) -> Self {
            self.$name = value;
            self
        }
    };
}
impl RecognizerConfig {
    pub fn builder() -> Self {
        Self::default()
    }
    pub fn model_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_dir = path.into();
        self
    }
    setter!(device, Device);
    setter!(precision, Precision);
    setter!(language, Language);
    setter!(cpu_fallback, bool);
    setter!(intel_int8, bool);
    setter!(itn, bool);
    setter!(threads, usize);
    pub fn build(self) -> Result<Self> {
        ensure!(
            !self.intel_int8 || (self.precision == Precision::Fp16 && self.device != Device::Cpu),
            "Intel INT8 requires Vulkan and FP16"
        );
        ensure!((1..=256).contains(&self.threads), "threads must be 1..256");
        ensure!(
            (1..=60).contains(&self.segment_seconds),
            "segment_seconds must be 1..60"
        );
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct Transcript {
    pub text: String,
    pub language: Option<String>,
    pub emotion: Option<String>,
    pub events: Vec<String>,
    pub tokens: Vec<usize>,
    pub audio_duration_ms: f64,
    pub preprocessing_ms: f64,
    pub inference_ms: f64,
    pub decoding_ms: f64,
    pub total_ms: f64,
    /// True when only final frame IDs cross back to the CPU per segment.
    pub resident: bool,
    pub subgroup_fp16: bool,
    pub int8_projections: bool,
    pub encoder: &'static str,
    pub backend: &'static str,
    pub device: String,
    pub precision: Precision,
    pub real_time_factor: f64,
    pub fallback_reason: Option<String>,
    #[serde(skip)]
    pub inference_time: Duration,
}

struct Session {
    model: Model,
    device: burn::tensor::Device,
    backend: &'static str,
    name: String,
    precision: Precision,
    reason: Option<String>,
}
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        anyhow::anyhow!(
            "Burn execution failed: {}",
            p.downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic")
        )
    })?
}
impl Session {
    fn cpu(dir: &Path, reason: Option<String>) -> Result<Self> {
        let model = guarded(|| {
            Model::load(
                dir,
                &burn::tensor::Device::new(burn_flex::FlexDevice),
                Precision::Fp32,
            )
        })?;
        Ok(Self {
            model,
            device: burn::tensor::Device::new(burn_flex::FlexDevice),
            backend: "cpu",
            name: "Burn Flex".into(),
            precision: Precision::Fp32,
            reason,
        })
    }
    fn gpu(c: &RecognizerConfig) -> Result<Self> {
        let gpu = sensevkoice_backend::open(&c.device, c.precision)?;
        let model = if c.intel_int8 {
            ensure!(
                gpu.precision == Precision::Fp16 && std::env::var_os("SVK_BURN_ONLY").is_none(),
                "Intel INT8 requires native FP16 kernels"
            );
            Model::load_intel_int8(&c.model_dir, &gpu.device, &gpu.setup)?
        } else if std::env::var_os("SVK_BURN_ONLY").is_some() {
            Model::load(&c.model_dir, &gpu.device, gpu.precision)?
        } else {
            Model::load_wgpu(&c.model_dir, &gpu.device, gpu.precision, &gpu.setup)?
        };
        gpu.device.sync().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(Self {
            model,
            device: gpu.device,
            backend: "vulkan",
            name: gpu.name,
            precision: gpu.precision,
            reason: None,
        })
    }
}
pub struct Recognizer {
    config: RecognizerConfig,
    frontend: audio::Frontend,
    decoder: decoder::Decoder,
    session: Mutex<Session>,
    pool: rayon::ThreadPool,
}
fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.
}
#[derive(Serialize)]
pub struct MemoryPool {
    pub wgsl_bytes: u64,
    pub bytes_in_use: u64,
    pub bytes_reserved: u64,
    pub bytes_padding: u64,
}
impl Recognizer {
    pub fn memory_pool(&self) -> Result<Option<MemoryPool>> {
        let session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("session unavailable"))?;
        Ok(session.device.memory_pool_usage().map(|p| MemoryPool {
            wgsl_bytes: session.model.encoder_bytes(),
            bytes_in_use: p.bytes_in_use,
            bytes_reserved: p.bytes_reserved,
            bytes_padding: p.bytes_padding,
        }))
    }
    pub fn new(config: RecognizerConfig) -> Result<Self> {
        let c = config.build()?;
        let frontend = audio::Frontend::load(&c.model_dir)?;
        let decoder = decoder::Decoder::load(&c.model_dir)?;
        let session = if c.device == Device::Cpu {
            Session::cpu(&c.model_dir, None)?
        } else {
            match guarded(|| Session::gpu(&c)) {
                Ok(s) => s,
                Err(e) if c.cpu_fallback => Session::cpu(&c.model_dir, Some(format!("{e:#}")))?,
                Err(e) => return Err(e),
            }
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(c.threads)
            .build()?;
        Ok(Self {
            config: c,
            frontend,
            decoder,
            session: Mutex::new(session),
            pool,
        })
    }
    pub fn transcribe_file(&self, path: impl AsRef<Path>) -> Result<Transcript> {
        let start = Instant::now();
        let pcm = audio::read_wav(path.as_ref()).context("reading WAV")?;
        self.run(&pcm, start, &AtomicBool::new(false))
    }
    pub fn transcribe_pcm(&self, samples: &[f32], rate: u32) -> Result<Transcript> {
        self.transcribe_cancellable(samples, rate, &AtomicBool::new(false))
    }
    pub fn transcribe_i16(&self, samples: &[i16], rate: u32) -> Result<Transcript> {
        self.transcribe_pcm(
            &samples
                .iter()
                .map(|&v| v as f32 / 32768.)
                .collect::<Vec<_>>(),
            rate,
        )
    }
    /// Cancellation is cooperative at utterance and segment boundaries.
    pub fn transcribe_cancellable(
        &self,
        samples: &[f32],
        rate: u32,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        let start = Instant::now();
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        let pcm = audio::resample(samples, rate)?;
        self.run(&pcm, start, cancel)
    }
    fn run(&self, pcm: &[f32], start: Instant, cancel: &AtomicBool) -> Result<Transcript> {
        let c = &self.config;
        let ranges = audio::segments(pcm, 16000 * c.segment_seconds, None)?;
        let mut prep = start.elapsed();
        let mut infer = Duration::ZERO;
        let mut decode = Duration::ZERO;
        let mut parts = Vec::new();
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("session unavailable"))?;
        for range in ranges {
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            let t = Instant::now();
            let features = self.pool.install(|| self.frontend.extract(&pcm[range]))?;
            prep += t.elapsed();
            let t = Instant::now();
            let predict = |s: &Session| guarded(|| s.model.predict(&features, c.language, c.itn));
            let ids = if session.backend == "cpu" {
                self.pool.install(|| predict(&session))?
            } else {
                match predict(&session) {
                    Ok(ids) => ids,
                    Err(e) if c.cpu_fallback && parts.is_empty() => {
                        *session = Session::cpu(&c.model_dir, Some(format!("{e:#}")))?;
                        self.pool.install(|| predict(&session))?
                    }
                    Err(e) => return Err(e),
                }
            };
            infer += t.elapsed();
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            let t = Instant::now();
            parts.push(self.decoder.decode_ids(&ids)?);
            decode += t.elapsed();
        }
        let t = Instant::now();
        let d = decoder::merge(parts);
        decode += t.elapsed();
        let audio_duration_ms = pcm.len() as f64 / 16.;
        let total_ms = ms(start.elapsed());
        Ok(Transcript {
            text: d.text,
            language: d.language,
            emotion: d.emotion,
            events: d.events,
            tokens: d.tokens,
            audio_duration_ms,
            preprocessing_ms: ms(prep),
            inference_ms: ms(infer),
            decoding_ms: ms(decode),
            total_ms,
            real_time_factor: total_ms / audio_duration_ms,
            resident: session.model.resident(),
            subgroup_fp16: session.model.subgroup_fp16(),
            int8_projections: session.model.int8_projections(),
            encoder: if session.model.encoder_bytes() > 0 {
                "wgsl"
            } else {
                "burn"
            },
            backend: session.backend,
            device: session.name.clone(),
            precision: session.precision,
            inference_time: infer,
            fallback_reason: session.reason.clone(),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configuration() {
        fn shared<T: Send + Sync>() {}
        shared::<Recognizer>();
        assert!(
            RecognizerConfig::builder()
                .intel_int8(true)
                .build()
                .is_err()
        );
        assert!(
            RecognizerConfig::builder()
                .intel_int8(true)
                .precision(Precision::Fp16)
                .device(Device::Cpu)
                .build()
                .is_err()
        );
        assert!(RecognizerConfig::builder().threads(0).build().is_err());
        assert!(Recognizer::new(RecognizerConfig::builder().model_dir("missing-dir")).is_err());
    }
}
