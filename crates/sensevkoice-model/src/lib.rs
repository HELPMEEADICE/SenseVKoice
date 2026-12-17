//! Single-utterance SenseVoiceSmall, using Burn 0.22 runtime device dispatch.
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    DType, Device, FloatDType, Tensor, TensorData,
    activation::{relu, softmax},
    module::layer_norm,
    ops::PadMode,
};
use safetensors::{Dtype, tensor::Metadata};
use sensevkoice_core::{Features, Language, Logits, Precision};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

mod fast;
const VOCAB: usize = 25055;
const INPUT: usize = 560;
type Matrix = Tensor<2>;
type Trace<'a> = dyn FnMut(&str, &Matrix) -> Result<()> + 'a;

struct Linear {
    w: Matrix,
    b: Matrix,
}
impl Linear {
    fn apply(&self, x: Matrix) -> Matrix {
        x.matmul(self.w.clone()) + self.b.clone()
    }
}
struct Norm {
    w: Tensor<1>,
    b: Tensor<1>,
}
impl Norm {
    fn apply(&self, x: Matrix) -> Matrix {
        layer_norm(x, self.w.clone(), Some(self.b.clone()), 1e-5)
    }
}
struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Linear,
    out: Linear,
    memory: Tensor<3>,
    ffn_dtype: FloatDType,
    up: Linear,
    down: Linear,
}
/// The checkpoint stays on the requested device across calls.
pub struct Model {
    fast: Option<fast::Encoder>,
    blocks: Vec<Block>,
    after: Norm,
    tp: Norm,
    ctc: Head,
    embedding: Vec<f32>,
    device: Device,
    dtype: FloatDType,
}

enum Head {
    Burn(Box<Linear>),
    Tiled(Box<fast::ctc::Projection>),
}
struct Reader<'a> {
    file: File,
    header: Metadata,
    start: u64,
    device: &'a Device,
    dtype: DType,
}
impl Reader<'_> {
    fn raw(&self, key: &str, shape: &[usize]) -> Result<(Vec<u8>, Dtype)> {
        let tensor = self
            .header
            .info(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            (tensor.dtype == Dtype::F32
                || (self.dtype == DType::F16 && tensor.dtype == Dtype::F16))
                && tensor.shape == shape,
            "expected float {shape:?} for {key}, got {:?} {:?}",
            tensor.dtype,
            tensor.shape
        );
        // Read one validated tensor at a time. Loading a second complete checkpoint
        // alongside the resident weights would cost another 893 MiB of host RAM.
        let (lo, hi) = tensor.data_offsets;
        let mut raw = vec![0u8; hi - lo];
        let mut f = &self.file;
        f.seek(SeekFrom::Start(self.start + lo as u64))?;
        f.read_exact(&mut raw)?;
        let finite = if tensor.dtype == Dtype::F16 {
            raw.as_chunks::<2>()
                .0
                .iter()
                .all(|&b| u16::from_le_bytes(b) & 0x7c00 != 0x7c00)
        } else {
            raw.as_chunks::<4>()
                .0
                .iter()
                .all(|&b| f32::from_le_bytes(b).is_finite())
        };
        ensure!(finite, "nonfinite {key}");
        Ok((raw, tensor.dtype))
    }
    fn values(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (raw, dtype) = self.raw(key, shape)?;
        Ok(if dtype == Dtype::F16 {
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| half::f16::from_le_bytes(b).to_f32())
                .collect()
        } else {
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        })
    }
    fn tensor<const N: usize>(
        &self,
        key: &str,
        shape: [usize; N],
        dtype: DType,
    ) -> Result<Tensor<N>> {
        if dtype == DType::F16 && self.header.info(key).is_some_and(|t| t.dtype == Dtype::F16) {
            let (raw, _) = self.raw(key, &shape)?;
            let vals: Vec<half::f16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(half::f16::from_le_bytes)
                .collect();
            return Ok(Tensor::from_data(
                TensorData::new(vals, shape),
                (self.device, dtype),
            ));
        }
        Ok(Tensor::from_data(
            TensorData::new(self.values(key, &shape)?, shape),
            (self.device, dtype),
        ))
    }
    fn norm(&self, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm {
            w: self.tensor(&format!("{name}.weight"), [n], DType::F32)?,
            b: self.tensor(&format!("{name}.bias"), [n], DType::F32)?,
        })
    }
    fn linear(&self, name: &str, input: usize, out: usize) -> Result<Linear> {
        self.linear_as(name, input, out, self.dtype)
    }
    fn linear_as(&self, name: &str, input: usize, out: usize, dtype: DType) -> Result<Linear> {
        Ok(Linear {
            w: self.tensor(&format!("{name}.weight"), [input, out], dtype)?,
            b: self
                .tensor(&format!("{name}.bias"), [out], dtype)?
                .reshape([1, out]),
        })
    }
    fn block(&self, p: &str, n: usize) -> Result<Block> {
        // The final main encoder FFN overflows IEEE half on the upstream Korean sample.
        let ffn_dtype = if p == "encoder.encoders.48" || self.dtype == DType::F32 {
            FloatDType::F32
        } else {
            FloatDType::F16
        };
        Ok(Block {
            ffn_dtype,
            norm1: self.norm(&format!("{p}.norm1"), n)?,
            norm2: self.norm(&format!("{p}.norm2"), 512)?,
            qkv: self.linear(&format!("{p}.self_attn.linear_q_k_v"), n, 1536)?,
            out: self.linear(&format!("{p}.self_attn.linear_out"), 512, 512)?,
            memory: self
                .tensor(
                    &format!("{p}.self_attn.fsmn_block.weight"),
                    [11, 512],
                    self.dtype,
                )?
                .transpose()
                .reshape([1, 512, 11]),
            up: self.linear_as(
                &format!("{p}.feed_forward.w_1"),
                512,
                2048,
                ffn_dtype.into(),
            )?,
            down: self.linear_as(
                &format!("{p}.feed_forward.w_2"),
                2048,
                512,
                ffn_dtype.into(),
            )?,
        })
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
    pub fn load(dir: &Path, device: &Device, precision: Precision) -> Result<Self> {
        Self::load_inner(dir, device, precision, None, false)
    }
    pub fn load_wgpu(
        dir: &Path,
        device: &Device,
        precision: Precision,
        setup: &burn::tensor::wgpu::WgpuSetup,
    ) -> Result<Self> {
        Self::load_inner(dir, device, precision, Some(setup), false)
    }
    /// Opt in to Intel mixed INT8 projections with FP16 activations.
    pub fn load_intel_int8(
        dir: &Path,
        device: &Device,
        setup: &burn::tensor::wgpu::WgpuSetup,
    ) -> Result<Self> {
        Self::load_inner(dir, device, Precision::Fp16, Some(setup), true)
    }
    /// Replay the current encoder plan with GPU timestamps, returning cumulative milliseconds.
    pub fn profile_encoder(&self) -> Result<std::collections::BTreeMap<&'static str, f64>> {
        self.fast
            .as_ref()
            .context("WGSL encoder not active")?
            .measure()
    }
    pub fn encoder_bytes(&self) -> u64 {
        self.fast.as_ref().map_or(0, fast::Encoder::bytes)
            + match &self.ctc {
                Head::Burn(_) => 0,
                Head::Tiled(p) => p.bytes(),
            }
    }
    fn load_inner(
        dir: &Path,
        device: &Device,
        precision: Precision,
        setup: Option<&burn::tensor::wgpu::WgpuSetup>,
        int8: bool,
    ) -> Result<Self> {
        let half = dir.join("model.fp16.safetensors");
        let packed = setup.is_some() && precision == Precision::Fp16 && half.is_file();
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
        let dtype = match precision {
            Precision::Fp16 => FloatDType::F16,
            Precision::Fp32 => FloatDType::F32,
        };
        let r = Reader {
            file,
            header,
            start,
            device,
            dtype: dtype.into(),
        };

        let fast = setup
            .map(|s| fast::Encoder::load(&r, s, precision == Precision::Fp16, int8))
            .transpose()?;
        let mut blocks = Vec::new();
        if fast.is_none() {
            blocks.push(r.block("encoder.encoders0.0", INPUT)?);
            for (stack, count) in [("encoders", 49), ("tp_encoders", 20)] {
                for i in 0..count {
                    blocks.push(r.block(&format!("encoder.{stack}.{i}"), 512)?)
                }
            }
        }
        Ok(Self {
            fast,
            blocks,
            after: r.norm("encoder.after_norm", 512)?,
            tp: r.norm("encoder.tp_norm", 512)?,
            ctc: match setup {
                Some(setup) if matches!(setup.adapter.get_info().vendor, 0x8086 | 0x10de) => {
                    Head::Tiled(Box::new(fast::ctc::Projection::load(
                        &r,
                        setup,
                        precision == Precision::Fp16,
                        int8,
                    )?))
                }
                _ => Head::Burn(Box::new(r.linear("ctc.ctc_lo", 512, VOCAB)?)),
            },
            embedding: r.values("embed.weight", &[16, INPUT])?,
            device: device.clone(),
            dtype,
        })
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
    /// Whether Intel subgroup projections accumulate in half precision.
    pub fn subgroup_fp16(&self) -> bool {
        self.fast.as_ref().is_some_and(|f| f.subgroup)
    }
    pub fn int8_projections(&self) -> bool {
        self.fast.as_ref().is_some_and(|f| f.int8)
    }
    /// Normal prediction reads only the final frame IDs on this path.
    pub fn resident(&self) -> bool {
        matches!(self.ctc, Head::Tiled(_))
    }

    fn run(
        &self,
        features: &Features,
        language: Language,
        itn: bool,
        mut trace: Option<&mut Trace<'_>>,
        mark: &mut impl FnMut(&'static str) -> Result<()>,
    ) -> Result<Matrix> {
        let input = self.prepare(features, language, itn)?;
        let t = features.frames + 4;
        let mut x = if let Some(encoder) = &self.fast {
            if let Some(f) = trace.as_mut() {
                f(
                    "embedding",
                    &Matrix::from_data(TensorData::new(input.clone(), [t, INPUT]), &self.device),
                )?;
            }
            encoder.run(&input, &self.device, trace.as_deref_mut())?
        } else {
            let x = Matrix::from_data(
                TensorData::new(input, [t, INPUT]),
                (&self.device, DType::F32),
            );
            if let Some(f) = trace.as_mut() {
                f("embedding", &x)?
            }
            x
        };
        mark(if self.fast.is_some() {
            "wgsl_encoder"
        } else {
            "embedding"
        })?;
        for (i, b) in self.blocks.iter().enumerate() {
            if i == 50 {
                x = self.after.apply(x)
            }
            let h = b.norm1.apply(x.clone()).cast(self.dtype);
            mark("norm1_cast")?;
            let qkv = b.qkv.apply(h);
            mark("qkv")?;
            let heads = |a: Matrix| a.reshape([t, 4, 128]).swap_dims(0, 1);
            let q = heads(qkv.clone().narrow(1, 0, 512)) * 128f32.sqrt().recip();
            let k = heads(qkv.clone().narrow(1, 512, 512));
            let v = qkv.narrow(1, 1024, 512);
            mark("split_scale")?;
            let score = q.matmul(k.swap_dims(1, 2));
            mark("qk")?;
            let probs = softmax(score.cast(FloatDType::F32), 2).cast(self.dtype);
            mark("softmax_cast")?;
            let att = probs.matmul(heads(v.clone()));
            mark("av")?;
            let context = b.out.apply(att.swap_dims(0, 1).reshape([t, 512]));
            mark("attention_output")?;
            // Depthwise convolution over the value sequence, no batch padding.
            let windows: Tensor<3> = v
                .clone()
                .pad([(5, 5), (0, 0)], PadMode::Constant(0.))
                .unfold(0, 11, 1);
            mark("fsmn_unfold")?;
            let memory = (windows * b.memory.clone()).sum_dim(2).reshape([t, 512]) + v;
            mark("fsmn_reduce")?;
            if let Some(f) = trace.as_mut() {
                f(&format!("attention{i}"), &context)?;
                f(&format!("fsmn{i}"), &memory)?
            }
            let sanm = context.cast(FloatDType::F32) + memory.cast(FloatDType::F32);
            x = if i == 0 { sanm } else { x + sanm };
            mark("sanm_residual")?;
            let h = b.norm2.apply(x.clone()).cast(b.ffn_dtype);
            mark("norm2_cast")?;
            let h = b.up.apply(h);
            mark("ffn_up")?;
            let h = relu(h);
            mark("relu")?;
            let h = b.down.apply(h);
            mark("ffn_down")?;
            x = x + h.cast(FloatDType::F32);
            mark("ffn_residual")?;
            if let Some(f) = trace.as_mut() {
                f(&format!("layer{i}"), &x)?
            }
        }
        let h = self.tp.apply(x).cast(self.dtype);
        mark("tp_norm_cast")?;
        let y = match &self.ctc {
            Head::Burn(proj) => proj.apply(h),
            Head::Tiled(proj) => proj.apply(h)?,
        };
        mark("ctc")?;
        if let Some(f) = trace.as_mut() {
            f("logits", &y)?
        }
        Ok(y)
    }

    /// Return raw per-frame class IDs. The CTC collapse is the decoder's job.
    pub fn predict(&self, x: &Features, language: Language, itn: bool) -> Result<Vec<usize>> {
        self.predict_marked(x, language, itn, &mut |_| Ok(()))
    }

    /// Diagnostic prediction. The observer can synchronize after each named operation.
    /// Synchronizing changes fusion and queueing, so measure normal prediction separately.
    pub fn predict_marked(
        &self,
        x: &Features,
        language: Language,
        itn: bool,
        mark: &mut impl FnMut(&'static str) -> Result<()>,
    ) -> Result<Vec<usize>> {
        if let (Some(encoder), Head::Tiled(head)) = (&self.fast, &self.ctc) {
            let input = self.prepare(x, language, itn)?;
            mark("conditioning")?;
            let ids = encoder.predict(&input, head)?;
            mark("resident_encoder_ctc_ids")?;
            return Ok(ids);
        }
        let logits = self.run(x, language, itn, None, mark)?;
        let width = logits.dims()[1];
        if self.dtype == FloatDType::F16 {
            ensure!(
                logits.clone().is_finite().all().try_into_scalar::<bool>()?,
                "non-finite FP16 logits, retry with FP32"
            );
            mark("finite_check")?;
        }
        let ids = logits.argmax(1);
        mark("argmax")?;
        let ids = ids.try_into_vec_as::<i32>()?;
        mark("readback")?;
        ensure!(
            ids.iter().all(|&id| (0..width as i32).contains(&id)),
            "invalid argmax"
        );
        Ok(ids.into_iter().map(|v| v as usize).collect())
    }

    pub fn forward(&self, x: &Features, language: Language, itn: bool) -> Result<Logits> {
        let data = self
            .run(x, language, itn, None, &mut |_| Ok(()))?
            .try_into_vec_as::<f32>()?;
        ensure!(data.iter().all(|x| x.is_finite()), "nonfinite logits");
        Ok(Logits {
            data,
            frames: x.frames + 4,
            vocab: VOCAB,
        })
    }

    /// Diagnostic pass. A callback can read intermediate tensors for numerical comparisons.
    pub fn trace(
        &self,
        x: &Features,
        language: Language,
        itn: bool,
        mut observe: impl FnMut(&str, &Matrix) -> Result<()>,
    ) -> Result<()> {
        let _ = self.run(x, language, itn, Some(&mut observe), &mut |_| Ok(()))?;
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
    fn missing_checkpoint() {
        assert!(
            Model::load(
                Path::new("missing_model_dir"),
                &Device::flex(),
                Precision::Fp32
            )
            .is_err()
        );
    }
}
