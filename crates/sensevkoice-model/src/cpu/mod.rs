//! Single-utterance FP32 SANM. Activations are row-major [time, channels].
mod gemm;
use super::{Output, Reader, Trace};
use anyhow::{Result, ensure};
use gemm::Projection;
use rayon::prelude::*;
use std::sync::Mutex;

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}
impl Norm {
    fn load(reader: &Reader, prefix: &str, n: usize) -> Result<Self> {
        Ok(Self {
            scale: reader.values(&format!("{prefix}.weight"), &[n])?,
            bias: reader.values(&format!("{prefix}.bias"), &[n])?,
        })
    }
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let n = self.scale.len();
        out.par_chunks_exact_mut(n)
            .zip(x.par_chunks_exact(n))
            .for_each(|(y, row)| {
                let mean = row.iter().sum::<f32>() / n as f32;
                let variance = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
                let factor = (variance + 1e-5).sqrt().recip();
                for i in 0..n {
                    y[i] = (row[i] - mean) * factor * self.scale[i] + self.bias[i];
                }
            });
    }
}
struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Projection,
    out: Projection,
    memory: Vec<f32>,
    up: Projection,
    down: Projection,
}

fn projection(reader: &Reader, prefix: &str, k: usize, n: usize) -> Result<Projection> {
    let w = reader.values(&format!("{prefix}.weight"), &[k, n])?;
    let b = reader.values(&format!("{prefix}.bias"), &[n])?;
    Ok(Projection::pack(k, &w, b))
}

impl Block {
    fn load(r: &Reader, p: &str, k: usize) -> Result<Self> {
        Ok(Self {
            norm1: Norm::load(r, &format!("{p}.norm1"), k)?,
            norm2: Norm::load(r, &format!("{p}.norm2"), 512)?,
            qkv: projection(r, &format!("{p}.self_attn.linear_q_k_v"), k, 1536)?,
            out: projection(r, &format!("{p}.self_attn.linear_out"), 512, 512)?,
            memory: r.values(&format!("{p}.self_attn.fsmn_block.weight"), &[11, 512])?,
            up: projection(r, &format!("{p}.feed_forward.w_1"), 512, 2048)?,
            down: projection(r, &format!("{p}.feed_forward.w_2"), 2048, 512)?,
        })
    }
}

// Process each query independently, reusing one score row per Rayon task.
// Memory is O(T * workers) instead of O(T^2) for the full attention matrix.
fn attention(qkv: &[f32], dst: &mut [f32]) {
    let t = qkv.len() / 1536;
    dst.par_chunks_exact_mut(128).enumerate().for_each_init(
        || vec![0.; t],
        |score, (idx, out)| {
            let head = idx % 4 * 128;
            let start = idx / 4 * 1536 + head;
            let mut query = [0.; 128];
            for (i, v) in query.iter_mut().enumerate() {
                *v = qkv[start + i] * 128f32.sqrt().recip();
            }
            let mut max = f32::NEG_INFINITY;
            for (s, row) in score.iter_mut().zip(qkv.chunks_exact(1536)) {
                let key = &row[512 + head..512 + head + 128];
                let mut sums = [0.; 8];
                for (q, k) in query.chunks_exact(8).zip(key.chunks_exact(8)) {
                    for j in 0..8 {
                        sums[j] += q[j] * k[j];
                    }
                }
                *s = sums.iter().sum();
                max = max.max(*s);
            }
            let mut total = 0.;
            for s in score.iter_mut() {
                *s = (*s - max).exp();
                total += *s;
            }
            out.fill(0.);
            for (&s, row) in score.iter().zip(qkv.chunks_exact(1536)) {
                let p = s / total;
                for (v, &value) in out.iter_mut().zip(&row[1024 + head..]) {
                    *v += p * value;
                }
            }
        },
    );
}
fn fsmn(qkv: &[f32], weights: &[f32], out: &mut [f32]) {
    let t = qkv.len() / 1536;
    out.par_chunks_exact_mut(512)
        .enumerate()
        .for_each(|(r, row)| {
            row.fill(0.);
            for frame in r.saturating_sub(5)..(r + 6).min(t) {
                let tap = (frame + 5 - r) * 512;
                let v = &qkv[frame * 1536 + 1024..][..512];
                let w = &weights[tap..tap + 512];
                for j in 0..512 {
                    row[j] += v[j] * w[j];
                }
            }
            let v = &qkv[r * 1536 + 1024..][..512];
            for j in 0..512 {
                row[j] += v[j];
            }
        });
}

#[derive(Default)]
struct Workspace {
    state: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    context: Vec<f32>,
    intermediate: Vec<f32>,
    packed: Vec<f32>,
}
pub(super) struct Encoder {
    blocks: Vec<Block>,
    after: Norm,
    tp: Norm,
    ctc: Projection,
    work: Mutex<Workspace>,
}
impl Encoder {
    pub(super) fn load(r: &Reader) -> Result<Self> {
        let mut blocks = Vec::with_capacity(70);
        blocks.push(Block::load(r, "encoder.encoders0.0", 560)?);
        for (stack, count) in [("encoders", 49), ("tp_encoders", 20)] {
            for i in 0..count {
                blocks.push(Block::load(r, &format!("encoder.{stack}.{i}"), 512)?);
            }
        }
        Ok(Self {
            blocks,
            after: Norm::load(r, "encoder.after_norm", 512)?,
            tp: Norm::load(r, "encoder.tp_norm", 512)?,
            ctc: projection(r, "ctc.ctc_lo", 512, 25055)?,
            work: Mutex::default(),
        })
    }
    pub(super) fn bytes(&self) -> u64 {
        let norm = |n: &Norm| (n.scale.len() + n.bias.len()) * 4;
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                norm(&b.norm1)
                    + norm(&b.norm2)
                    + b.qkv.bytes()
                    + b.out.bytes()
                    + b.memory.len() * 4
                    + b.up.bytes()
                    + b.down.bytes()
            })
            .sum::<usize>();
        (blocks + norm(&self.after) + norm(&self.tp) + self.ctc.bytes()) as u64
    }
    pub(super) fn run(
        &self,
        input: &[f32],
        mut trace: Option<&mut Trace<'_>>,
        logits: bool,
    ) -> Result<Output> {
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(560),
            "expected [T,560]"
        );
        let t = input.len() / 560;
        let n = t * 512;
        let mut guard = self
            .work
            .lock()
            .map_err(|_| anyhow::anyhow!("CPU workspace unavailable"))?;
        let Workspace {
            state,
            norm,
            qkv,
            context,
            intermediate,
            packed,
        } = &mut *guard;
        state.resize(n, 0.);
        norm.resize(input.len(), 0.);
        qkv.resize(t * 1536, 0.);
        context.resize(n, 0.);
        intermediate.resize(t * 2048, 0.);
        for (i, b) in self.blocks.iter().enumerate() {
            if i == 50 {
                self.after.apply(state, &mut norm[..n]);
                state.copy_from_slice(&norm[..n]);
            }
            let x = if i == 0 { input } else { state.as_slice() };
            b.norm1.apply(x, &mut norm[..x.len()]);
            b.qkv.apply(&norm[..x.len()], qkv, packed);
            attention(qkv, &mut norm[..n]);
            b.out.apply(&norm[..n], context, packed);
            fsmn(qkv, &b.memory, &mut norm[..n]);
            if let Some(f) = trace.as_mut() {
                f(&format!("attention{i}"), context)?;
                f(&format!("fsmn{i}"), &norm[..n])?;
            }
            for j in 0..n {
                let sum = context[j] + norm[j];
                state[j] = if i == 0 { sum } else { state[j] + sum };
            }
            b.norm2.apply(state, &mut norm[..n]);
            b.up.apply(&norm[..n], intermediate, packed);
            for v in intermediate.iter_mut() {
                *v = v.max(0.);
            }
            b.down.apply(intermediate, context, packed);
            for j in 0..n {
                state[j] += context[j];
            }
            if let Some(f) = trace.as_mut() {
                f(&format!("layer{i}"), state)?;
            }
        }
        let h = &mut norm[..n];
        self.tp.apply(state, h);
        if let Some(f) = trace.as_mut() {
            f("tp_norm", h)?;
        }
        if logits || trace.is_some() {
            let mut data = vec![0.; t * 25055];
            let mut tmp = Vec::new();
            self.ctc.apply(h, &mut data, &mut tmp);
            ensure!(data.iter().all(|v| v.is_finite()), "nonfinite logits");
            if let Some(f) = trace {
                f("logits", &data)?;
            }
            Ok(Output::Logits(data))
        } else {
            Ok(Output::Ids(self.ctc.ids(h, packed)?))
        }
    }
}
