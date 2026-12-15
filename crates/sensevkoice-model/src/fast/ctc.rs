//! Intel's generic projection at 25,055 classes is particularly expensive.
//! Widening its final row by one lane allows vector loads. No padded token
//! may enter the decoder. Keep diagnostics and normal inference on the same GEMM.
use super::*;
use crate::{Matrix, VOCAB};
const WIDTH: usize = VOCAB + 1;
const GROUPS: usize = WIDTH.div_ceil(256);
pub(crate) struct Projection {
    setup: WgpuSetup,
    weights: [Buffer; 2],
    half: bool,
    cache: Mutex<Cache>,
}
#[derive(Default)]
struct Cache {
    pipelines: HashMap<String, w::ComputePipeline>,
    plan: Option<ProjectionPlan>,
}
struct ProjectionPlan {
    rows: usize,
    input: Buffer,
    logits: Buffer,
    top: Buffer,
    staging: Buffer,
    ops: Vec<Dispatch>,
}
impl Projection {
    pub(crate) fn load(r: &Reader<'_>, setup: &WgpuSetup, half: bool) -> Result<Self> {
        let weight = |key: &str, shape: &[usize]| -> Result<Buffer> {
            let (raw, dtype) = r.raw(key, shape)?;
            let bytes = if half { 2 } else { 4 };
            let mut padded = vec![0u8; shape.iter().product::<usize>() / VOCAB * WIDTH * bytes];
            let size = if dtype == safetensors::Dtype::F16 {
                2
            } else {
                4
            };
            ensure!(half || size == 4, "mismatched CTC dtype");
            for (dst, src) in padded
                .chunks_exact_mut(WIDTH * bytes)
                .zip(raw.chunks_exact(VOCAB * size))
            {
                if size == bytes {
                    dst[..src.len()].copy_from_slice(src);
                } else {
                    for (out, b) in dst
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<4>().0)
                    {
                        out.copy_from_slice(
                            &half::f16::from_f32(f32::from_le_bytes(*b)).to_le_bytes(),
                        );
                    }
                }
            }
            Ok(setup
                .device
                .create_buffer_init(&w::util::BufferInitDescriptor {
                    label: Some(key),
                    contents: &padded,
                    usage: U::STORAGE,
                }))
        };
        let weights = [
            weight("ctc.ctc_lo.weight", &[512, VOCAB])?,
            weight("ctc.ctc_lo.bias", &[VOCAB])?,
        ];
        setup.queue.submit([]);
        Ok(Self {
            setup: setup.clone(),
            weights,
            half,
            cache: Mutex::default(),
        })
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.weights.iter().map(Buffer::size).sum::<u64>()
            + self
                .cache
                .lock()
                .ok()
                .and_then(|c| {
                    c.plan
                        .as_ref()
                        .map(|p| p.input.size() + p.logits.size() + p.top.size() + p.staging.size())
                })
                .unwrap_or_default()
    }
    fn plan(
        &self,
        rows: usize,
        pipelines: &mut HashMap<String, w::ComputePipeline>,
    ) -> Result<ProjectionPlan> {
        let dev = &self.setup.device;
        let alloc = |size: usize, usage: U| {
            dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let bytes = if self.half { 2 } else { 4 };
        let input = alloc(rows * 512 * bytes, U::COPY_DST | U::STORAGE);
        let logits = alloc(rows * WIDTH * bytes, U::COPY_SRC | U::STORAGE);
        let top = alloc(rows * GROUPS * 8, U::COPY_SRC | U::STORAGE);
        let staging = alloc(rows * GROUPS * 8, U::COPY_DST | U::MAP_READ);
        let mut b = Builder {
            tile: matmul::Tile::M32K8,
            dev,
            pipelines,
            ops: vec![],
            captures: vec![],
            trace: false,
        };
        b.linear(
            &input,
            &self.weights,
            &logits,
            (rows, 512, WIDTH),
            self.half,
            false,
        )?;
        b.kernel(
            include_str!("top.wgsl"),
            self.half,
            &[&logits, &top],
            (GROUPS as u32, rows as u32, 1),
        )?;
        Ok(ProjectionPlan {
            rows,
            input,
            logits,
            top,
            staging,
            ops: b.ops,
        })
    }
    pub(crate) fn apply(&self, h: Matrix, compact: bool) -> Result<(Matrix, Vec<usize>)> {
        let device = h.device();
        let rows = h.dims()[0];
        let dev = &self.setup.device;
        let queue = &self.setup.queue;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("CTC lock poisoned"))?;
        if cache.plan.as_ref().is_none_or(|p| p.rows != rows) {
            cache.plan = Some(self.plan(rows, &mut cache.pipelines)?);
        }
        let p = cache.plan.as_ref().context("missing CTC plan")?;
        if self.half {
            let data = h.try_into_vec_as::<half::f16>()?;
            queue.write_buffer(
                &p.input,
                0,
                bytemuck::cast_slice::<u16, u8>(data.as_slice().reinterpret_cast()),
            );
        } else {
            queue.write_buffer(
                &p.input,
                0,
                bytemuck::cast_slice(&h.try_into_vec_as::<f32>()?),
            );
        }
        let mut cmd = dev.create_command_encoder(&Default::default());
        let (scores, ids, width) = if compact {
            encode(&mut cmd, &p.ops);
            cmd.copy_buffer_to_buffer(&p.top, 0, &p.staging, 0, p.top.size());
            queue.submit([cmd.finish()]);
            let raw = read(dev, &p.staging, p.top.size(), false)?;
            let mut values = Vec::with_capacity(rows * GROUPS);
            let mut ids = Vec::with_capacity(rows * GROUPS);
            for &[score, id] in raw.as_chunks::<2>().0 {
                ensure!(
                    score.is_finite() && id >= 0. && id < VOCAB as f32,
                    "invalid CTC score or index"
                );
                values.push(score);
                ids.push(id as usize);
            }
            (values, ids, GROUPS)
        } else {
            encode(&mut cmd, &p.ops[..1]);
            let stage = dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size: p.logits.size(),
                usage: U::MAP_READ | U::COPY_DST,
                mapped_at_creation: false,
            });
            cmd.copy_buffer_to_buffer(&p.logits, 0, &stage, 0, p.logits.size());
            queue.submit([cmd.finish()]);
            let raw = read(dev, &stage, stage.size(), self.half)?;
            (
                raw.as_chunks::<WIDTH>()
                    .0
                    .iter()
                    .flat_map(|row| row[..VOCAB].iter().copied())
                    .collect(),
                vec![],
                VOCAB,
            )
        };
        Ok((
            Matrix::from_data(TensorData::new(scores, [rows, width]), &device),
            ids,
        ))
    }
}
