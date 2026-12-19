//! Single-utterance SenseVoice Small with checkpoint-specific native kernels.
use anyhow::{Context, Result, bail, ensure};
use safetensors::{Dtype, tensor::Metadata};
use sensevkoice_backend::Gpu;
use sensevkoice_core::{Device, Features, Language, Logits, Precision};
use std::sync::Arc;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

mod cpu;
mod vulkan;
pub use vulkan::vulkan_gemm;
const VOCAB: usize = 25055;
const INPUT: usize = 560;
type Trace<'a> = dyn FnMut(&str, &[f32]) -> Result<()> + 'a;
enum Output {
    Ids(Vec<usize>),
    Logits(Vec<f32>),
}
enum Engine {
    Cpu(Box<cpu::Encoder>),
    Vulkan(Box<vulkan::Encoder>),
}
pub struct Model {
    engine: Engine,
    embedding: Vec<f32>,
}
struct Reader {
    file: std::sync::Mutex<File>,
    header: Metadata,
    start: u64,
    packed: bool,
}
impl Reader {
    fn open(dir: &Path, fp16: bool) -> Result<Self> {
        let half = dir.join("model.fp16.safetensors");
        let packed = fp16 && half.is_file();
        let mut file = File::open(if packed {
            half
        } else {
            dir.join("model.safetensors")
        })
        .context("open model weights")?;
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)?;
        let length = u64::from_le_bytes(prefix);
        ensure!(
            (1..=4_194_304).contains(&length),
            "invalid checkpoint header size"
        );
        let mut bytes = vec![0u8; length as usize];
        file.read_exact(&mut bytes)?;
        let header: Metadata =
            serde_json::from_slice(&bytes).context("invalid SafeTensors metadata")?;
        if packed {
            ensure!(
                header
                    .metadata()
                    .as_ref()
                    .and_then(|m| m.get("layout"))
                    .map(String::as_str)
                    == Some("sensevkoice-v1-fp16"),
                "invalid packed layout, regenerate with tools/pack/pack.py"
            );
        }
        ensure!(
            header.tensors().len() == 917,
            "unexpected checkpoint parameter count"
        );
        let start = length + 8;
        ensure!(
            start.checked_add(header.data_len() as u64) == Some(file.metadata()?.len()),
            "checkpoint length mismatch"
        );

        Ok(Self {
            file: std::sync::Mutex::new(file),
            header,
            start,
            packed,
        })
    }
    fn tensor(&self, key: &str, shape: &[usize]) -> Result<(Dtype, usize, usize)> {
        let tensor = self
            .header
            .info(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            (tensor.dtype == Dtype::F32 || (self.packed && tensor.dtype == Dtype::F16))
                && tensor.shape == shape,
            "expected float {shape:?} for {key}, got {:?} {:?}",
            tensor.dtype,
            tensor.shape
        );

        let (lo, hi) = tensor.data_offsets;
        Ok((tensor.dtype, lo, hi - lo))
    }
    fn read(&self, lo: usize, out: &mut [u8]) -> Result<()> {
        // Keep each seek and its read atomic while other workers pack
        // validated blocks. All reads refer to the same open checkpoint.
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow::anyhow!("checkpoint lock poisoned"))?;
        file.seek(SeekFrom::Start(self.start + lo as u64))?;
        file.read_exact(out)?;
        Ok(())
    }
    fn raw<'a>(
        &self,
        key: &str,
        shape: &[usize],
        buf: &'a mut Vec<u8>,
    ) -> Result<(&'a [u8], Dtype)> {
        let (dtype, lo, len) = self.tensor(key, shape)?;
        // Reuse initialized storage across differently sized projections. Only
        // expose the current tensor, never the stale tail of a larger one.
        if buf.len() < len {
            buf.resize(len, 0);
        }
        let raw = &mut buf[..len];
        self.read(lo, raw)?;
        let finite = if dtype == Dtype::F16 {
            raw.as_chunks::<2>().0.iter().fold(true, |ok, &b| {
                ok & (u16::from_le_bytes(b) & 0x7c00 != 0x7c00)
            })
        } else {
            raw.as_chunks::<4>()
                .0
                .iter()
                .fold(true, |ok, &b| ok & f32::from_le_bytes(b).is_finite())
        };
        ensure!(finite, "nonfinite {key}");
        Ok((raw, dtype))
    }

    fn read_f32(&self, key: &str, lo: usize, len: usize, out: &mut Vec<f32>) -> Result<()> {
        // Keep the full worker buffer initialized between projections.
        if out.len() < len / 4 {
            out.resize(len / 4, 0.);
        }
        let out = &mut out[..len / 4];
        self.read(lo, bytemuck::cast_slice_mut(out))?;
        #[cfg(target_endian = "big")]
        for v in out.iter_mut() {
            *v = f32::from_bits(v.to_bits().swap_bytes());
        }
        ensure!(
            out.iter().fold(true, |ok, v| ok & v.is_finite()),
            "nonfinite {key}"
        );
        Ok(())
    }

    // Decode one tensor at a time, directly into aligned storage on LE hosts.
    fn values(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (dtype, lo, len) = self.tensor(key, shape)?;
        if dtype == Dtype::F32 {
            let mut out = Vec::new();
            self.read_f32(key, lo, len, &mut out)?;
            return Ok(out);
        }
        let mut buf = Vec::new();
        let (bytes, _) = self.raw(key, shape, &mut buf)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| half::f16::from_le_bytes(b).to_f32())
            .collect())
    }
}
fn condition(language: Language, itn: bool) -> [usize; 4] {
    [
        match language {
            Language::Auto => 0,
            Language::Zh => 3,
            Language::En => 4,
            Language::Yue => 7,
            Language::Ja => 11,
            Language::Ko => 12,
        },
        1,
        2,
        if itn { 14 } else { 15 },
    ]
}

fn encode_positions(x: &mut [f32]) {
    // Cache the common prefix across recognizers. Longer sequences retain
    // the original calculation without keeping unbounded per-length state.
    static PREFIX: [std::sync::OnceLock<[f32; INPUT]>; 256] =
        [const { std::sync::OnceLock::new() }; 256];
    fn position(t: usize) -> [f32; INPUT] {
        let mut pos = [0.; INPUT];
        static FREQUENCIES: std::sync::LazyLock<[f32; 280]> = std::sync::LazyLock::new(|| {
            let step = -(10000f32.ln() / 279.);
            std::array::from_fn(|i| (i as f32 * step).exp())
        });
        for (i, &frequency) in FREQUENCIES.iter().enumerate() {
            let angle = (t + 1) as f32 * frequency;
            (pos[i], pos[i + 280]) = angle.sin_cos();
        }
        pos
    }
    for (t, row) in x.as_chunks_mut::<INPUT>().0.iter_mut().enumerate() {
        let extra;
        let pos = if let Some(pos) = PREFIX.get(t) {
            pos.get_or_init(|| position(t))
        } else {
            extra = position(t);
            &extra
        };
        for (v, p) in row.iter_mut().zip(pos) {
            *v = *v * 512f32.sqrt() + p;
        }
    }
}

impl Model {
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        let r = Reader::open(dir, false)?;
        Ok(Self {
            embedding: r.values("embed.weight", &[16, INPUT])?,
            engine: Engine::Cpu(Box::new(cpu::Encoder::load(&r)?)),
        })
    }
    /// Read and validate the final projection while the Vulkan loader
    /// initializes. Never use a packed checkpoint after an FP32 fallback.
    pub fn open_vulkan(
        dir: &Path,
        device: &Device,
        precision: Precision,
        int8: bool,
    ) -> Result<(Self, Arc<Gpu>)> {
        let (gpu, pending) = std::thread::scope(|scope| {
            let pending = std::thread::Builder::new()
                .spawn_scoped(scope, || vulkan::Checkpoint::open(dir, precision));
            let gpu = sensevkoice_backend::open(device, precision);
            (gpu, pending.map(|worker| worker.join()))
        });
        let gpu = gpu?;
        // Discard speculative data (including any read error) before
        // opening a different file for a device without half support.
        let model = if let Ok(result) = pending
            && gpu.precision == precision
        {
            let checkpoint =
                result.map_err(|_| anyhow::anyhow!("checkpoint reader panicked"))??;
            Self::from_checkpoint(checkpoint, gpu.clone(), int8)?
        } else {
            Self::load_vulkan(dir, gpu.clone(), int8)?
        };
        Ok((model, gpu))
    }
    pub fn load_vulkan(dir: &Path, gpu: Arc<Gpu>, int8: bool) -> Result<Self> {
        let checkpoint = vulkan::Checkpoint::open(dir, gpu.precision)?;
        Self::from_checkpoint(checkpoint, gpu, int8)
    }

    fn from_checkpoint(checkpoint: vulkan::Checkpoint, gpu: Arc<Gpu>, int8: bool) -> Result<Self> {
        ensure!(
            !int8 || (gpu.precision == Precision::Fp16 && gpu.properties.vendor_id == 0x8086),
            "Intel INT8 requires Intel Vulkan FP16"
        );
        Ok(Self {
            embedding: checkpoint.reader.values("embed.weight", &[16, INPUT])?,
            engine: Engine::Vulkan(Box::new(vulkan::Encoder::load(checkpoint, gpu, int8)?)),
        })
    }
    pub fn profile_encoder(&self) -> Result<std::collections::BTreeMap<&'static str, f64>> {
        match &self.engine {
            Engine::Vulkan(g) => g.measure(),
            Engine::Cpu(_) => bail!("GPU timestamps require Vulkan"),
        }
    }
    /// Live and allocated bytes in encoder buffers, excluding driver internals.
    pub fn buffer_bytes(&self) -> (u64, u64) {
        match &self.engine {
            Engine::Cpu(c) => {
                let bytes = c.bytes();
                let (used, reserved) = c.scratch_bytes();
                (bytes + used, bytes + reserved)
            }
            Engine::Vulkan(g) => (g.bytes(), g.reserved()),
        }
    }
    pub fn encoder_bytes(&self) -> u64 {
        match &self.engine {
            Engine::Cpu(c) => c.bytes(),
            Engine::Vulkan(g) => g.bytes(),
        }
    }
    fn prepare(&self, features: &Features, language: Language, itn: bool) -> Result<Vec<f32>> {
        ensure!(
            features.frames > 0 && features.frames.checked_mul(INPUT) == Some(features.data.len()),
            "expected nonempty [T,560] input"
        );
        // A non-short-circuit reduction lets LLVM vectorize the common valid case.
        let finite = features.data.iter().fold(true, |ok, v| ok & v.is_finite());
        ensure!(finite, "nonfinite input");
        let t = features.frames + 4;
        let mut input = Vec::with_capacity(t * INPUT);
        for id in condition(language, itn) {
            input.extend_from_slice(&self.embedding[id * INPUT..(id + 1) * INPUT])
        }
        input.extend_from_slice(&features.data);
        encode_positions(&mut input);
        Ok(input)
    }

    pub fn subgroup_fp16(&self) -> bool {
        matches!(&self.engine,Engine::Vulkan(v) if v.subgroup)
    }
    pub fn int8_projections(&self) -> bool {
        matches!(&self.engine,Engine::Vulkan(v) if v.int8)
    }
    pub fn resident(&self) -> bool {
        matches!(self.engine, Engine::Vulkan(_))
    }
    fn run(&self, input: &[f32], trace: Option<&mut Trace<'_>>, logits: bool) -> Result<Output> {
        match &self.engine {
            Engine::Cpu(c) => c.run(input, trace, logits),
            Engine::Vulkan(g) => g.run(input, trace, logits),
        }
    }
    /// Return raw per-frame class IDs. The CTC collapse is the decoder's job.
    pub fn predict(&self, x: &Features, language: Language, itn: bool) -> Result<Vec<usize>> {
        self.predict_marked(x, language, itn, &mut |_| Ok(()))
    }

    pub fn predict_marked(
        &self,
        x: &Features,
        language: Language,
        itn: bool,
        mark: &mut impl FnMut(&'static str) -> Result<()>,
    ) -> Result<Vec<usize>> {
        let input = self.prepare(x, language, itn)?;
        mark("conditioning")?;
        let Output::Ids(ids) = self.run(&input, None, false)? else {
            bail!("expected frame IDs")
        };
        mark("encoder_ctc_ids")?;
        ensure!(
            ids.len() == x.frames + 4 && ids.iter().all(|&id| id < VOCAB),
            "invalid frame IDs"
        );
        Ok(ids)
    }
    pub fn forward(&self, x: &Features, language: Language, itn: bool) -> Result<Logits> {
        let input = self.prepare(x, language, itn)?;
        let Output::Logits(data) = self.run(&input, None, true)? else {
            bail!("expected logits")
        };
        ensure!(
            data.len() == (x.frames + 4) * VOCAB && data.iter().all(|v| v.is_finite()),
            "invalid logits"
        );
        Ok(Logits {
            data,
            frames: x.frames + 4,
            vocab: VOCAB,
        })
    }
    pub fn trace(
        &self,
        x: &Features,
        language: Language,
        itn: bool,
        mut observe: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let input = self.prepare(x, language, itn)?;
        observe("embedding", &input)?;
        self.run(&input, Some(&mut observe), true)?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditioning() {
        assert_eq!(condition(Language::Yue, true), [7, 1, 2, 14]);
        assert_eq!(condition(Language::Ko, false), [12, 1, 2, 15]);
    }
    #[test]
    fn positions() {
        let mut x = [0.; 1120];
        encode_positions(&mut x);
        assert_eq!(x[0], 1f32.sin());
        assert_eq!(x[840], 2f32.cos());
        assert!((x[279] - 1e-4).abs() < 1e-9);
    }
    #[test]
    fn positions_across_cache_boundary() {
        let mut x = vec![0.; 257 * INPUT];
        encode_positions(&mut x);
        let step = -(10000f32.ln() / 279.);
        for t in [255, 256] {
            let row = &x[t * INPUT..];
            for i in 0..280 {
                let angle = (t + 1) as f32 * (i as f32 * step).exp();
                let (sin, cos) = angle.sin_cos();
                assert!((row[i] - sin).abs() < 1e-6);
                assert!((row[i + 280] - cos).abs() < 1e-6);
            }
        }
    }
    #[test]
    fn checkpoint_integrity() -> Result<()> {
        // Build a minimal, valid index with the production parameter count.
        // No model weights or scripting environment are needed in CI.
        let dir = std::env::temp_dir().join(format!(
            "sensevkoice-reader-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                for name in ["model.safetensors", "model.fp16.safetensors"] {
                    let _ = std::fs::remove_file(self.0.join(name));
                }
                let _ = std::fs::remove_dir(&self.0);
            }
        }
        let _fixture = Fixture(dir.clone());
        let full = dir.join("model.safetensors");
        let half = dir.join("model.fp16.safetensors");
        std::fs::write(&full, u64::MAX.to_le_bytes())?;
        assert!(Reader::open(&dir, false).is_err());
        let build = |packed: bool, layout: &str| -> Result<Vec<u8>> {
            let width = if packed { 2 } else { 4 };
            let dtype = if packed { "F16" } else { "F32" };
            let mut meta = serde_json::json!({"__metadata__":{"layout":layout}});
            for i in 0..917 {
                meta[i.to_string()] = serde_json::json!({"shape":[1],"dtype":dtype,"data_offsets":[i*width,(i+1)*width]});
            }
            let header = serde_json::to_vec(&meta)?;
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend(header);
            for i in 0..917 {
                let v = if i == 916 { f32::INFINITY } else { i as f32 };
                if packed {
                    data.extend(half::f16::from_f32(v).to_le_bytes());
                } else {
                    data.extend(v.to_le_bytes());
                }
            }
            Ok(data)
        };
        let full_data = build(false, "sensevkoice-v1")?;
        std::fs::write(&full, &full_data[0..full_data.len() - 1])?;
        assert!(Reader::open(&dir, false).is_err());
        std::fs::write(&full, full_data)?;
        let reader = Reader::open(&dir, true)?;
        assert!(!reader.packed);
        assert_eq!(reader.values("611", &[1])?, [611.]);
        assert!(reader.values("0", &[2]).is_err());
        assert!(reader.values("absent", &[1]).is_err());
        assert!(reader.values("916", &[1]).is_err());
        assert!(reader.raw("916", &[1], &mut Vec::new()).is_err());
        std::fs::write(&half, build(true, "wrong")?)?;
        assert!(Reader::open(&dir, true).is_err());
        std::fs::write(&half, build(true, "sensevkoice-v1-fp16")?)?;
        let packed = Reader::open(&dir, true)?;
        assert!(packed.packed);
        assert_eq!(packed.values("615", &[1])?, [615.]);
        assert!(packed.values("916", &[1]).is_err());
        assert!(!Reader::open(&dir, false)?.packed);
        Ok(())
    }

    #[test]
    fn missing_checkpoint() {
        assert!(Model::load_cpu(Path::new("missing_model_dir")).is_err());
    }
}
