//! Intel's generic projection at 25,055 classes is particularly expensive.
//! Widening its final row by one lane allows vector loads. No padded token
//! may enter the decoder. Keep diagnostics and normal inference on the same GEMM.
use super::*;
use crate::{Matrix, VOCAB};
const WIDTH: usize = VOCAB + 1;
const GROUPS: usize = WIDTH.div_ceil(256);
pub(crate) struct Projection {
    setup: WgpuSetup,
    weights: quant::Projection,
    norm: [Buffer; 2],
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
    // Keep the binding identity. Equal frame counts can refer to different
    // encoder buffers after a diagnostic pass or a plan replacement.
    quant_bytes: u64,
    hidden: Option<Buffer>,
    ids: Option<Buffer>,
    input: Buffer,
    logits: Buffer,
    top: Buffer,
    staging: Buffer,
    ops: Vec<Dispatch>,
}
impl Projection {
    pub(crate) fn load(r: &Reader<'_>, setup: &WgpuSetup, half: bool, int8: bool) -> Result<Self> {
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
        let param = |key: &str| -> Result<Buffer> {
            let (raw, dtype) = r.raw(key, &[512])?;
            ensure!(dtype == safetensors::Dtype::F32, "expected FP32 {key}");
            Ok(setup
                .device
                .create_buffer_init(&w::util::BufferInitDescriptor {
                    label: Some(key),
                    contents: &raw,
                    usage: U::STORAGE,
                }))
        };
        let weights = if int8 {
            let [w, b] = weights;
            quant::Projection::quantize(w, WIDTH, b, setup, &mut HashMap::new())?
        } else {
            quant::Projection {
                pair: weights,
                scales: None,
            }
        };
        let norm = [
            param("encoder.tp_norm.weight")?,
            param("encoder.tp_norm.bias")?,
        ];
        setup.queue.submit([]);
        Ok(Self {
            setup: setup.clone(),
            weights,
            norm,
            half,
            cache: Mutex::default(),
        })
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.weights
            .pair
            .iter()
            .chain(self.weights.scales.iter())
            .chain(&self.norm)
            .map(Buffer::size)
            .sum::<u64>()
            + self
                .cache
                .lock()
                .ok()
                .and_then(|c| {
                    c.plan.as_ref().map(|p| {
                        p.quant_bytes
                            + p.input.size()
                            + p.logits.size()
                            + p.top.size()
                            + p.staging.size()
                            + p.ids.as_ref().map_or(0, Buffer::size)
                    })
                })
                .unwrap_or_default()
    }
    fn plan(
        &self,
        rows: usize,
        hidden: Option<&Buffer>,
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
        let ids = hidden.map(|_| alloc(rows * 4, U::COPY_SRC | U::STORAGE));
        let staging = alloc(
            if hidden.is_some() {
                rows * 4
            } else {
                rows * WIDTH * bytes
            },
            U::COPY_DST | U::MAP_READ,
        );
        let mut b = Builder {
            // Keep FP32 accumulation for logits, including the padded tail.
            subgroup: false,
            tile: if self.setup.adapter.get_info().vendor == 0x10de {
                matmul::Tile::M16K16
            } else {
                matmul::Tile::M32K8
            },
            dev,
            pipelines,
            ops: vec![],
            captures: vec![],
            trace: false,
        };
        if let Some(x) = hidden {
            b.norm(x, &self.norm, &input, self.half, (rows as u32, 1, 1), false)?;
        }
        let tmp = self.weights.scales.as_ref().map(|_| {
            let narrow = alloc(rows * 512, U::STORAGE);
            quant::Scratch {
                wide: narrow.clone(),
                narrow,
                scales: alloc(rows * 4, U::STORAGE),
            }
        });
        b.projection(
            &input,
            &self.weights,
            &logits,
            (rows, 512, WIDTH),
            self.half,
            tmp.as_ref(),
        )?;
        if let Some(output) = &ids {
            b.kernel(
                include_str!("top.wgsl"),
                self.half,
                &[&logits, &top],
                (GROUPS as u32, rows as u32, 1),
            )?;
            b.kernel(
                include_str!("finish.wgsl"),
                false,
                &[&top, output],
                (rows as u32, 1, 1),
            )?;
        }
        Ok(ProjectionPlan {
            quant_bytes: tmp
                .as_ref()
                .map_or(0, |x| x.narrow.size() + x.scales.size()),
            hidden: hidden.cloned(),
            ids,
            rows,
            input,
            logits,
            top,
            staging,
            ops: b.ops,
        })
    }
    /// Append the resident head to the encoder command buffer. Only the
    /// per-frame token ids cross the device boundary, once, after reduction.
    pub(crate) fn predict(
        &self,
        hidden: &Buffer,
        rows: usize,
        mut cmd: w::CommandEncoder,
    ) -> Result<Vec<usize>> {
        ensure!(
            rows > 0 && hidden.size() == (rows * 512 * 4) as u64,
            "unexpected final hidden shape"
        );
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("CTC lock poisoned"))?;
        if cache
            .plan
            .as_ref()
            .is_none_or(|p| p.rows != rows || p.hidden.as_ref() != Some(hidden))
        {
            cache.plan = None;
            cache.plan = Some(self.plan(rows, Some(hidden), &mut cache.pipelines)?);
        }
        let p = cache.plan.as_ref().context("missing CTC plan")?;
        let ids = p.ids.as_ref().context("missing CTC id output")?;
        encode(&mut cmd, &p.ops);
        cmd.copy_buffer_to_buffer(ids, 0, &p.staging, 0, ids.size());
        self.setup.queue.submit([cmd.finish()]);
        read(&self.setup.device, &p.staging, ids.size(), false)?
            .into_iter()
            .map(|id| {
                ensure!(
                    id >= 0. && id < VOCAB as f32 && id.fract() == 0.,
                    "invalid CTC logits or token, retry with FP32"
                );
                Ok(id as usize)
            })
            .collect()
    }

    pub(crate) fn apply(&self, h: Matrix) -> Result<Matrix> {
        let device = h.device();
        let rows = h.dims()[0];
        let dev = &self.setup.device;
        let queue = &self.setup.queue;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("CTC lock poisoned"))?;
        if cache
            .plan
            .as_ref()
            .is_none_or(|p| p.rows != rows || p.hidden.is_some())
        {
            cache.plan = Some(self.plan(rows, None, &mut cache.pipelines)?);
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
        encode(&mut cmd, &p.ops);
        cmd.copy_buffer_to_buffer(&p.logits, 0, &p.staging, 0, p.logits.size());
        queue.submit([cmd.finish()]);
        let raw = read(dev, &p.staging, p.logits.size(), self.half)?;
        let scores: Vec<_> = raw
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .flat_map(|row| row[..VOCAB].iter().copied())
            .collect();
        Ok(Matrix::from_data(
            TensorData::new(scores, [rows, VOCAB]),
            &device,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sensevkoice_core::{Device, Precision};

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn resident_winners() -> Result<()> {
        let adapters = sensevkoice_backend::list_devices()?;
        ensure!(!adapters.is_empty(), "no adapters");
        for adapter in adapters {
            let gpu = sensevkoice_backend::open(&Device::Vulkan(adapter.index), Precision::Fp16)?;
            for half in [false, true] {
                if half && gpu.precision != Precision::Fp16 {
                    continue;
                }
                let dev = &gpu.setup.device;
                // Row 0 ties across groups and in a group. Row 1 has an invalid
                // padding value. A bad score in any valid class poisons row 2.
                let mut data = vec![-5.0f32; WIDTH * 4];
                data[255] = 7.;
                data[256] = 7.;
                data[253] = 7.;
                data[WIDTH + VOCAB - 1] = 1.;
                data[WIDTH + VOCAB] = f32::NAN;
                data[WIDTH * 2 + VOCAB - 1] = f32::INFINITY;
                let bytes = if half {
                    data.iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect::<Vec<u8>>()
                } else {
                    bytemuck::cast_slice(&data).to_vec()
                };
                let logits = dev.create_buffer_init(&w::util::BufferInitDescriptor {
                    label: None,
                    contents: &bytes,
                    usage: U::STORAGE,
                });
                let alloc = |size, usage| {
                    dev.create_buffer(&w::BufferDescriptor {
                        label: None,
                        size,
                        usage,
                        mapped_at_creation: false,
                    })
                };
                let top = alloc((GROUPS * 8 * 4) as u64, U::STORAGE);
                let ids = alloc(16, U::STORAGE | U::COPY_SRC);
                let stage = alloc(16, U::COPY_DST | U::MAP_READ);
                let mut pipelines = HashMap::new();
                let mut builder = Builder {
                    subgroup: false,
                    tile: matmul::Tile::M32K8,
                    dev,
                    pipelines: &mut pipelines,
                    ops: vec![],
                    captures: vec![],
                    trace: false,
                };
                builder.kernel(
                    include_str!("top.wgsl"),
                    half,
                    &[&logits, &top],
                    (GROUPS as u32, 4, 1),
                )?;
                builder.kernel(include_str!("finish.wgsl"), false, &[&top, &ids], (4, 1, 1))?;
                let mut cmd = dev.create_command_encoder(&Default::default());
                encode(&mut cmd, &builder.ops);
                cmd.copy_buffer_to_buffer(&ids, 0, &stage, 0, 16);
                gpu.setup.queue.submit([cmd.finish()]);
                assert_eq!(
                    read(dev, &stage, 16, false)?,
                    [253., (VOCAB - 1) as f32, -1., 0.]
                );
            }
        }
        Ok(())
    }
}
