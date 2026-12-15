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
    blocks: Vec<Block>,
    after: Norm,
    tp: Norm,
    ctc: Linear,
    embedding: Vec<f32>,
    device: Device,
    dtype: FloatDType,
}

struct Reader<'a> {
    file: File,
    header: Metadata,
    start: u64,
    device: &'a Device,
    dtype: DType,
}
impl Reader<'_> {
    fn values(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self
            .header
            .info(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            tensor.dtype == Dtype::F32 && tensor.shape == shape,
            "expected FP32 {shape:?} for {key}, got {:?} {:?}",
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
        let data: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        ensure!(data.iter().all(|x| x.is_finite()), "nonfinite {key}");
        Ok(data)
    }
    fn tensor<const N: usize>(
        &self,
        key: &str,
        shape: [usize; N],
        dtype: DType,
    ) -> Result<Tensor<N>> {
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
    let scale = 512f32.sqrt();
    let step = -(10000f32.ln() / 279.);
    for (t, row) in x.as_chunks_mut::<INPUT>().0.iter_mut().enumerate() {
        for i in 0..280 {
            let angle = (t + 1) as f32 * (i as f32 * step).exp();
            let (s, c) = angle.sin_cos();
            row[i] = row[i] * scale + s;
            row[i + 280] = row[i + 280] * scale + c;
        }
    }
}

impl Model {
    pub fn load(dir: &Path, device: &Device, precision: Precision) -> Result<Self> {
        let mut file =
            File::open(dir.join("model.safetensors")).context("open model.safetensors")?;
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

        let mut blocks = vec![r.block("encoder.encoders0.0", INPUT)?];
        for (stack, count) in [("encoders", 49), ("tp_encoders", 20)] {
            for i in 0..count {
                blocks.push(r.block(&format!("encoder.{stack}.{i}"), 512)?)
            }
        }
        Ok(Self {
            blocks,
            after: r.norm("encoder.after_norm", 512)?,
            tp: r.norm("encoder.tp_norm", 512)?,
            ctc: r.linear("ctc.ctc_lo", 512, VOCAB)?,
            embedding: r.values("embed.weight", &[16, INPUT])?,
            device: device.clone(),
            dtype,
        })
    }

    fn run(
        &self,
        features: &Features,
        language: Language,
        itn: bool,
        mut trace: Option<&mut Trace<'_>>,
    ) -> Result<Matrix> {
        ensure!(
            features.frames > 0 && features.frames.checked_mul(INPUT) == Some(features.data.len()),
            "expected nonempty [T,560] input"
        );
        ensure!(
            features.data.iter().all(|v| v.is_finite()),
            "nonfinite input"
        );
        let t = features.frames + 4;
        let mut input = Vec::with_capacity(t * INPUT);
        for id in condition(language, itn) {
            input.extend_from_slice(&self.embedding[id * INPUT..(id + 1) * INPUT])
        }
        input.extend_from_slice(&features.data);
        encode_positions(&mut input);
        let mut x = Matrix::from_data(
            TensorData::new(input, [t, INPUT]),
            (&self.device, DType::F32),
        );
        if let Some(f) = trace.as_mut() {
            f("embedding", &x)?
        }
        for (i, b) in self.blocks.iter().enumerate() {
            if i == 50 {
                x = self.after.apply(x)
            }
            let qkv = b.qkv.apply(b.norm1.apply(x.clone()).cast(self.dtype));
            let heads = |a: Matrix| a.reshape([t, 4, 128]).swap_dims(0, 1);
            let q = heads(qkv.clone().narrow(1, 0, 512)) * 128f32.sqrt().recip();
            let k = heads(qkv.clone().narrow(1, 512, 512));
            let v = qkv.narrow(1, 1024, 512);
            let score = q.matmul(k.swap_dims(1, 2));
            let att = softmax(score.cast(FloatDType::F32), 2)
                .cast(self.dtype)
                .matmul(heads(v.clone()));
            let context = b.out.apply(att.swap_dims(0, 1).reshape([t, 512]));
            // Depthwise convolution over the value sequence, no batch padding.
            let windows: Tensor<3> = v
                .clone()
                .pad([(5, 5), (0, 0)], PadMode::Constant(0.))
                .unfold(0, 11, 1);
            let memory = (windows * b.memory.clone()).sum_dim(2).reshape([t, 512]) + v;
            if let Some(f) = trace.as_mut() {
                f(&format!("attention{i}"), &context)?;
                f(&format!("fsmn{i}"), &memory)?
            }
            let sanm = context.cast(FloatDType::F32) + memory.cast(FloatDType::F32);
            x = if i == 0 { sanm } else { x + sanm };
            let h = b.norm2.apply(x.clone()).cast(b.ffn_dtype);
            x = x + b.down.apply(relu(b.up.apply(h))).cast(FloatDType::F32);
            if let Some(f) = trace.as_mut() {
                f(&format!("layer{i}"), &x)?
            }
        }
        let y = self.ctc.apply(self.tp.apply(x).cast(self.dtype));
        if let Some(f) = trace.as_mut() {
            f("logits", &y)?
        }
        Ok(y)
    }

    /// Return raw per-frame class IDs. The CTC collapse is the decoder's job.
    pub fn predict(&self, x: &Features, language: Language, itn: bool) -> Result<Vec<usize>> {
        let logits = self.run(x, language, itn, None)?;
        if self.dtype == FloatDType::F16 {
            ensure!(
                logits.clone().is_finite().all().try_into_scalar::<bool>()?,
                "non-finite FP16 logits, retry with FP32"
            );
        }
        let ids = logits.argmax(1).try_into_vec_as::<i32>()?;
        ensure!(
            ids.iter().all(|&id| (0..VOCAB as i32).contains(&id)),
            "invalid argmax"
        );
        Ok(ids.into_iter().map(|v| v as usize).collect())
    }

    pub fn forward(&self, x: &Features, language: Language, itn: bool) -> Result<Logits> {
        let data = self.run(x, language, itn, None)?.try_into_vec_as::<f32>()?;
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
        let _ = self.run(x, language, itn, Some(&mut observe))?;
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
