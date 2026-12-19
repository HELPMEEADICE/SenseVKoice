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
            .for_each(|(y, row)| self.apply_row(row, y));
    }
    fn apply_row(&self, row: &[f32], y: &mut [f32]) {
        let n = self.scale.len();
        let mean = row.iter().sum::<f32>() / n as f32;
        let variance = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let factor = (variance + 1e-5).sqrt().recip();
        for i in 0..n {
            y[i] = (row[i] - mean) * factor * self.scale[i] + self.bias[i];
        }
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

fn projection(
    reader: &Reader,
    scratch: &mut Vec<f32>,
    prefix: &str,
    k: usize,
    n: usize,
) -> Result<Projection> {
    let name = format!("{prefix}.weight");
    let (dtype, lo, len) = reader.tensor(&name, &[k, n])?;
    ensure!(dtype == super::Dtype::F32, "expected FP32 for {name}");
    reader.read_f32(&name, lo, len, scratch)?;
    let b = reader.values(&format!("{prefix}.bias"), &[n])?;
    Ok(Projection::pack(k, &scratch[..len / 4], b))
}

impl Block {
    fn load(r: &Reader, scratch: &mut Vec<f32>, p: &str, k: usize) -> Result<Self> {
        Ok(Self {
            norm1: Norm::load(r, &format!("{p}.norm1"), k)?,
            norm2: Norm::load(r, &format!("{p}.norm2"), 512)?,
            qkv: projection(r, scratch, &format!("{p}.self_attn.linear_q_k_v"), k, 1536)?,
            out: projection(r, scratch, &format!("{p}.self_attn.linear_out"), 512, 512)?,
            memory: r.values(&format!("{p}.self_attn.fsmn_block.weight"), &[11, 512])?,
            up: projection(r, scratch, &format!("{p}.feed_forward.w_1"), 512, 2048)?,
            down: projection(r, scratch, &format!("{p}.feed_forward.w_2"), 2048, 512)?,
        })
    }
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
        // Indexed collection keeps SANM order independent of completion order.
        let blocks = (0..70usize)
            .into_par_iter()
            .with_min_len(4)
            .map_init(Vec::new, |scratch, index| match index {
                0 => Block::load(r, scratch, "encoder.encoders0.0", 560),
                1..=49 => Block::load(r, scratch, &format!("encoder.encoders.{}", index - 1), 512),
                _ => Block::load(
                    r,
                    scratch,
                    &format!("encoder.tp_encoders.{}", index - 50),
                    512,
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            blocks,
            after: Norm::load(r, "encoder.after_norm", 512)?,
            tp: Norm::load(r, "encoder.tp_norm", 512)?,
            ctc: projection(r, &mut Vec::new(), "ctc.ctc_lo", 512, 25055)?,
            work: Mutex::default(),
        })
    }
    pub(super) fn scratch_bytes(&self) -> (u64, u64) {
        let Ok(w) = self.work.try_lock() else {
            return (0, 0);
        };
        let buffers = [&w.state, &w.norm, &w.qkv, &w.context, &w.intermediate];
        let used = buffers.iter().map(|v| v.len() as u64 * 4).sum();
        let reserved = buffers.iter().map(|v| v.capacity() as u64 * 4).sum();
        (used, reserved)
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
        // A trace callback may run another prediction on the same model.
        // Use temporary storage on contention to avoid locking recursively
        // or blocking a Rayon worker needed by the current prediction.
        let mut temporary = Workspace::default();
        let mut guard = match self.work.try_lock() {
            Ok(guard) => Some(guard),
            // Every live activation is overwritten before use on each run.
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        let Workspace {
            state,
            norm,
            qkv,
            context,
            intermediate,
        } = guard.as_deref_mut().unwrap_or(&mut temporary);
        state.resize(n, 0.);
        norm.resize(input.len(), 0.);
        // QKV and both attention projections finish before FFN. Alternate
        // these buffers between packed output and row-major activations.
        qkv.resize(t * 2048, 0.);
        context.resize(n, 0.);
        intermediate.resize((t * 2048).max(512 * (t * 2 + t.next_multiple_of(16))), 0.);
        for (i, b) in self.blocks.iter().enumerate() {
            if i == 50 {
                self.after.apply(state, &mut norm[..n]);
                state.copy_from_slice(&norm[..n]);
            }
            let x = if i == 0 { input } else { state.as_slice() };
            b.norm1.apply(x, &mut norm[..x.len()]);
            let fused = &mut qkv[..t * 1536];
            b.qkv.apply(&norm[..x.len()], fused, intermediate);
            gemm::attention(fused, &mut norm[..n], intermediate);
            b.out.apply(&norm[..n], context, intermediate);
            fsmn(fused, &b.memory, &mut norm[..n]);
            if let Some(f) = trace.as_mut() {
                f(&format!("attention{i}"), context)?;
                f(&format!("fsmn{i}"), &norm[..n])?;
            }
            state
                .par_chunks_exact_mut(512)
                .zip(norm[..n].par_chunks_exact_mut(512))
                .zip(context.par_chunks_exact(512))
                .for_each(|((row, mem), attention)| {
                    for j in 0..512 {
                        let sum = attention[j] + mem[j];
                        row[j] = if i == 0 { sum } else { row[j] + sum };
                    }
                    b.norm2.apply_row(row, mem);
                });
            let intermediate = &mut intermediate[..t * 2048];
            b.up.apply_with::<true>(&norm[..n], intermediate, qkv);
            b.down.add_down(intermediate, state, qkv);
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

            self.ctc.apply(h, &mut data, qkv);
            ensure!(data.iter().all(|v| v.is_finite()), "nonfinite logits");
            if let Some(f) = trace {
                f("logits", &data)?;
            }
            Ok(Output::Logits(data))
        } else {
            Ok(Output::Ids(self.ctc.ids(h, qkv)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fsmn_tap_order_and_zero_padding() {
        let mut weights = vec![0.; 11 * 512];
        for (tap, row) in weights.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            row[0] = (tap + 1) as f32;
        }
        for t in [1usize, 4, 11, 17] {
            let mut qkv = vec![0.; 1536 * t];
            let mut output = vec![f32::NAN; 512 * t];
            for i in 0..t {
                qkv[i * 1536 + 1024] = (i + 1) as f32;
                qkv[i * 1536 + 1025] = 4.;
            }
            fsmn(&qkv, &weights, &mut output);
            for (r, row) in output.as_chunks::<512>().0.iter().enumerate() {
                let sum = (0..11)
                    .filter_map(|tap| {
                        let frame = (r + tap).checked_sub(5)?;
                        (frame < t).then_some((frame + 1) * (tap + 1))
                    })
                    .sum::<usize>();
                assert_eq!(row[0], (sum + r + 1) as f32);
                assert_eq!(row[1], 4.);
                assert!(row[2..].iter().all(|&v| v == 0.));
            }
        }
    }
    #[test]
    fn norm_constant_input_and_affine() {
        let norm = Norm {
            scale: vec![2., 3.],
            bias: vec![4., 5.],
        };
        let mut y = [0.; 4];
        norm.apply(&[3., 3., -2., 2.], &mut y);
        assert_eq!(&y[..2], &[4., 5.]);
        assert!((y[2] - 2.).abs() < 1e-5 && (y[3] - 8.).abs() < 1e-5);
    }
}
