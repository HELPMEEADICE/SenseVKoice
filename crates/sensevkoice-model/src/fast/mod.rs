//! Fused SANM execution on Burn's own Vulkan device and queue.
//! A resident head consumes the final hidden state in the last submission.
//! Diagnostic capture and full logits use an independent readback path.
use super::{Matrix, Reader, Trace};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    TensorData,
    wgpu::{WgpuSetup, wgpu as w},
};
use half::slice::HalfFloatSliceExt;
use std::{collections::HashMap, sync::Mutex};
use w::util::DeviceExt;
use w::{Buffer, BufferUsages as U};
pub(crate) mod ctc;
#[path = "../intel/dot8.rs"]
mod dot8;
#[path = "../intel/ffn.rs"]
mod ffn;
#[path = "../intel/matmul.rs"]
mod matmul;
mod nv_gemm;
mod quant;
mod timing;

struct Weights {
    norm1: [Buffer; 2],
    qkv: quant::Projection,
    out: quant::Projection,
    taps: Buffer,
    norm2: [Buffer; 2],
    up: quant::Projection,
    down: quant::Projection,
}
struct Dispatch {
    pipeline: w::ComputePipeline,
    group: w::BindGroup,
    grid: (u32, u32, u32),
}
struct Plan {
    frames: usize,
    fused_av: bool,
    fused_down: bool,
    input: Buffer,
    zero: Buffer,
    output: Buffer,
    staging: Buffer,
    ops: Vec<Dispatch>,
    captures: Vec<(usize, String, Buffer, bool)>,
    bytes: u64,
}
#[derive(Default)]
struct State {
    pipelines: HashMap<String, w::ComputePipeline>,
    plan: Option<Plan>,
}
pub(super) struct Encoder {
    setup: WgpuSetup,
    layers: Vec<Weights>,
    after: [Buffer; 2],
    half: bool,
    state: Mutex<State>,
    weights_bytes: u64,
    pub(super) subgroup: bool,
    pub(super) int8: bool,
}
fn prefix(half: bool) -> &'static str {
    if half {
        "enable f16; alias V=vec4<f16>;\n"
    } else {
        "alias V=vec4f;\n"
    }
}
// Short sequences need more independent groups to occupy the GPU.
fn nvidia_qk(t: u32) -> (&'static str, Grid) {
    let (shader, tile) = if t <= 128 {
        (include_str!("qk_nv_short.wgsl"), 8)
    } else {
        (include_str!("qk_nv.wgsl"), 16)
    };
    let d = t.div_ceil(tile);
    (shader, (d, d, 4))
}

// Bucket by length so different plans can reuse the same pipeline.
fn nvidia_av(frames: usize) -> String {
    format!(
        "const CAPACITY = {}u;\n{}",
        frames.next_power_of_two().max(128),
        include_str!("av_nv.wgsl")
    )
}

impl Encoder {
    pub(super) fn load(r: &Reader<'_>, setup: &WgpuSetup, half: bool, int8: bool) -> Result<Self> {
        let dev = &setup.device;
        let total = std::cell::Cell::new(0u64);
        let upload = |key: &str, shape: &[usize], fp16: bool| -> Result<Buffer> {
            let (raw, ty) = r.raw(key, shape)?;
            let mut converted;
            let contents = if fp16 && ty == safetensors::Dtype::F32 {
                converted = vec![half::f16::ZERO; raw.len() / 4];
                converted.convert_from_f32_slice(
                    bytemuck::try_cast_slice(&raw)
                        .map_err(|_| anyhow::anyhow!("unaligned weight"))?,
                );
                bytemuck::cast_slice::<u16, u8>(converted.as_slice().reinterpret_cast())
            } else {
                ensure!(
                    fp16 || ty == safetensors::Dtype::F32,
                    "invalid packed dtype {key}"
                );
                &raw
            };
            total.set(total.get() + contents.len() as u64);
            Ok(dev.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some(key),
                contents,
                usage: U::STORAGE,
            }))
        };
        let pair = |key: &str, k: usize, n: usize, fp16: bool| -> Result<[Buffer; 2]> {
            let shape = if k == 0 { vec![n] } else { vec![k, n] };
            Ok([
                upload(&format!("{key}.weight"), &shape, fp16)?,
                upload(&format!("{key}.bias"), &[n], fp16)?,
            ])
        };
        let info = setup.adapter.get_info();
        let subgroup = half
            && info.vendor == 0x8086
            && info.subgroup_min_size >= 8
            && dev.features().contains(w::Features::SUBGROUP)
            && std::env::var_os("SVK_WIDE_ACCUM").is_none();

        if int8 {
            ensure!(
                subgroup,
                "Intel INT8 requires Intel Vulkan FP16 with subgroups of at least eight lanes"
            );
            ensure!(
                dev.limits().max_storage_buffers_per_shader_stage >= 6,
                "INT8 requires 6 storage bindings"
            );
        }
        let mut pack_pipelines = HashMap::new();
        let mut project =
            |key: &str, k: usize, n: usize, fp: bool, index: usize| -> Result<quant::Projection> {
                // Keep sensitive early layers and the TP transition in floating point.
                // FFN 49 always uses FP32. See docs/performance/ROUND4.md.
                let enabled = int8 && fp && matches!(index,20..=39|41..=49|60..=69);
                if !enabled {
                    return Ok(quant::Projection {
                        pair: pair(key, k, n, fp)?,
                        scales: None,
                    });
                }
                let bias = upload(&format!("{key}.bias"), &[n], true)?;
                let source = upload(&format!("{key}.weight"), &[k, n], true)?;
                total.set(total.get() - source.size() / 2 + (n * 4) as u64);
                quant::Projection::quantize(source, n, bias, setup, &mut pack_pipelines)
            };
        let mut layers = Vec::with_capacity(70);
        for i in 0..70 {
            let p = match i {
                0 => "encoder.encoders0.0".into(),
                1..=49 => format!("encoder.encoders.{}", i - 1),
                _ => format!("encoder.tp_encoders.{}", i - 50),
            };
            let n = if i == 0 { 560 } else { 512 };
            let fp = half && i != 49;
            layers.push(Weights {
                norm1: pair(&format!("{p}.norm1"), 0, n, false)?,
                qkv: project(&format!("{p}.self_attn.linear_q_k_v"), n, 1536, half, i)?,
                out: project(&format!("{p}.self_attn.linear_out"), 512, 512, half, i)?,
                taps: upload(
                    &format!("{p}.self_attn.fsmn_block.weight"),
                    &[11, 512],
                    half,
                )?,
                norm2: pair(&format!("{p}.norm2"), 0, 512, false)?,
                up: project(&format!("{p}.feed_forward.w_1"), 512, 2048, fp, i)?,
                down: project(&format!("{p}.feed_forward.w_2"), 2048, 512, fp, i)?,
            });
            // Flush staging allocations incrementally instead of holding a full second model.
            if i % 4 == 3 {
                setup.queue.submit([]);
                dev.poll(w::PollType::Poll)?;
            }
        }
        let after = pair("encoder.after_norm", 0, 512, false)?;
        setup.queue.submit([]);
        Ok(Self {
            int8,
            subgroup,
            setup: setup.clone(),
            layers,
            after,
            half,
            state: Mutex::default(),
            weights_bytes: total.get(),
        })
    }
    pub(super) fn bytes(&self) -> u64 {
        self.weights_bytes
            + self
                .state
                .lock()
                .ok()
                .and_then(|s| s.plan.as_ref().map(|p| p.bytes))
                .unwrap_or_default()
    }
    fn build(
        &self,
        t: usize,
        pipelines: &mut HashMap<String, w::ComputePipeline>,
        trace: bool,
    ) -> Result<Plan> {
        ensure!(t <= 2048, "sequence too long for fused encoder");
        let dev = &self.setup.device;
        let info = self.setup.adapter.get_info();
        let mut builder = Builder {
            subgroup: self.subgroup,
            tile: if info.vendor == 0x10de {
                matmul::Tile::M16K16
            } else {
                matmul::Tile::M32K8
            },
            dev,
            pipelines,
            ops: Vec::new(),
            captures: Vec::new(),
            trace,
        };
        let bytes = std::cell::Cell::new(0u64);
        let alloc = |size: usize, usage: U| {
            bytes.set(bytes.get() + size as u64);
            dev.create_buffer(&w::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let temp = |cols: usize, half: bool| {
            alloc(
                t * cols * if half { 2 } else { 4 },
                U::STORAGE | U::COPY_SRC,
            )
        };
        let scratch = self.int8.then(|| quant::Scratch {
            narrow: alloc(t * 512, U::STORAGE),
            wide: alloc(t * 2048, U::STORAGE),
            scales: alloc(t * 4, U::STORAGE),
        });
        let h = self.half;
        let input = alloc(t * 560 * 4, U::STORAGE | U::COPY_DST);
        let x = alloc(t * 512 * 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let tp = temp(512, false);
        let staging = alloc(t * 512 * 4, U::COPY_DST | U::MAP_READ);
        let norm0 = temp(560, h);
        let norm = temp(512, h);
        let qkv = temp(1536, h);
        let scores = temp(t * 4, false);
        let att = temp(512, h);
        let context = temp(512, h);
        let memory = temp(512, false);
        let wide = temp(2048, h);
        let full_norm = temp(512, false);
        let full_wide = temp(2048, false);
        let full_down = temp(512, false);
        let grid = (t as u32, 1, 1);
        let d = (t as u32).div_ceil(16);
        let sg = self.subgroup;
        let nv = h && info.vendor == 0x10de;
        // Both reductions rely on a single, fully active 32-lane subgroup.
        let warp32 = nv
            && info.subgroup_min_size == 32
            && info.subgroup_max_size == 32
            && dev.features().contains(w::Features::SUBGROUP);
        let fused_down =
            nv && nv_gemm::supports(2048, 512, dev.limits().max_compute_workgroup_storage_size);
        let av_nv = warp32.then(|| nvidia_av(t));
        let (qk, qk_grid) = if sg {
            (include_str!("qk_sg.wgsl"), (d, (t as u32).div_ceil(8), 4))
        } else if nv && dev.limits().max_compute_workgroup_storage_size >= 2 * 528 * 8 {
            nvidia_qk(t as u32)
        } else {
            (include_str!("qk.wgsl"), (d, d, 4))
        };
        for (i, b) in self.layers.iter().enumerate() {
            if i == 50 {
                builder.norm(&x, &self.after, &tp, false, grid, false)?;
            }
            let residual = if i < 50 { &x } else { &tp };
            let (src, normed, k) = if i == 0 {
                (&input, &norm0, 560)
            } else {
                (residual, &norm, 512)
            };
            builder.norm(src, &b.norm1, normed, h, grid, warp32 && k == 512)?;
            builder.projection(normed, &b.qkv, &qkv, (t, k, 1536), h, scratch.as_ref())?;
            builder.kernel(qk, h, &[&qkv, &scores], qk_grid)?;
            if let Some(av) = &av_nv {
                builder.kernel(av, h, &[&qkv, &scores, &att], (4, t as u32, 1))?;
            } else {
                builder.kernel(
                    if sg {
                        include_str!("softmax8.wgsl")
                    } else {
                        include_str!("softmax.wgsl")
                    },
                    false,
                    &[&scores],
                    (4 * t as u32, 1, 1),
                )?;
                builder.kernel(
                    if sg {
                        include_str!("av_sg.wgsl")
                    } else {
                        include_str!("av.wgsl")
                    },
                    h,
                    &[&qkv, &scores, &att],
                    if sg {
                        (8, (t as u32).div_ceil(8), 1)
                    } else {
                        (4, (t as u32).div_ceil(4), 1)
                    },
                )?;
            }
            builder.projection(&att, &b.out, &context, (t, 512, 512), h, scratch.as_ref())?;
            builder.capture("attention", i, &context, h);
            builder.kernel(
                include_str!("fsmn.wgsl"),
                h,
                &[&qkv, &b.taps, &context, residual, &memory],
                grid,
            )?;
            builder.capture("fsmn", i, &memory, false);
            let (a, big, down, fp) = if i == 49 {
                (&full_norm, &full_wide, &full_down, false)
            } else {
                (&norm, &wide, &att, h)
            };
            builder.norm(residual, &b.norm2, a, fp, grid, warp32 && fp)?;
            builder.projection(a, &b.up, big, (t, 512, 2048), fp, scratch.as_ref())?;
            if fused_down && fp {
                builder.dispatch(
                    nv_gemm::down_residual(),
                    &[big, &b.down.pair[0], &b.down.pair[1], residual],
                    nv_gemm::grid(t, 512),
                )?;
            } else {
                builder.projection(big, &b.down, down, (t, 2048, 512), fp, scratch.as_ref())?;
                builder.kernel(include_str!("add.wgsl"), fp, &[down, residual], grid)?;
            }
            builder.capture("layer", i, residual, false);
        }
        Ok(Plan {
            fused_av: warp32,
            fused_down,
            frames: t,
            input,
            zero: x,
            output: tp,
            staging,
            ops: builder.ops,
            captures: builder.captures,
            bytes: bytes.get(),
        })
    }

    fn with_plan<R>(
        &self,
        input: &[f32],
        capture: bool,
        execute: impl FnOnce(&Plan, w::CommandEncoder) -> Result<R>,
    ) -> Result<R> {
        let t = input.len() / 560;
        let dev = &self.setup.device;
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("encoder lock poisoned"))?;
        if state
            .plan
            .as_ref()
            .is_none_or(|p| p.frames != t || p.captures.is_empty() == capture)
        {
            state.plan = None;
            state.plan = Some(self.build(t, &mut state.pipelines, capture)?);
        }
        let plan = state.plan.as_ref().context("missing dispatch plan")?;
        let queue = &self.setup.queue;
        queue.write_buffer(&plan.input, 0, bytemuck::cast_slice(input));
        let mut cmd = dev.create_command_encoder(&Default::default());
        // The first SANM has no input residual. Its output starts at zero on every call.
        cmd.clear_buffer(&plan.zero, 0, None);
        execute(plan, cmd)
    }

    /// Keep the plan locked through final readback to protect its scratch buffers.
    pub(super) fn predict(&self, input: &[f32], head: &ctc::Projection) -> Result<Vec<usize>> {
        self.with_plan(input, false, |plan, mut cmd| {
            // On short NVIDIA FP16 inputs, overlap GPU work with encoding
            // subsequent dispatches. Queue order protects scratch reuse, and
            // the plan stays locked until the single CTC readback completes.
            let mut remaining = plan.ops.as_slice();
            if plan.fused_av && plan.frames <= 128 {
                const BATCH: usize = 32;
                while remaining.len() > BATCH {
                    let (batch, rest) = remaining.split_at(BATCH);
                    encode(&mut cmd, batch);
                    self.setup.queue.submit([cmd.finish()]);
                    cmd = self
                        .setup
                        .device
                        .create_command_encoder(&Default::default());
                    remaining = rest;
                }
            }
            encode(&mut cmd, remaining);
            head.predict(&plan.output, plan.frames, cmd)
        })
    }

    pub(super) fn run(
        &self,
        input: &[f32],
        device: &burn::tensor::Device,
        mut trace: Option<&mut Trace<'_>>,
    ) -> Result<Matrix> {
        let t = input.len() / 560;
        let dev = &self.setup.device;
        let queue = &self.setup.queue;
        self.with_plan(input, trace.is_some(), |plan, mut cmd| {
            let mut start = 0;
            for (end, name, buf, is_half) in &plan.captures {
                encode(&mut cmd, &plan.ops[start..*end]);
                cmd.copy_buffer_to_buffer(buf, 0, &plan.staging, 0, buf.size());
                queue.submit([cmd.finish()]);
                let data = read(dev, &plan.staging, buf.size(), *is_half)?;
                if let Some(f) = trace.as_mut() {
                    f(
                        name,
                        &Matrix::from_data(TensorData::new(data, [t, 512]), device),
                    )?;
                }
                start = *end;
                cmd = dev.create_command_encoder(&Default::default());
            }
            encode(&mut cmd, &plan.ops[start..]);
            cmd.copy_buffer_to_buffer(&plan.output, 0, &plan.staging, 0, plan.output.size());
            queue.submit([cmd.finish()]);
            let data = read(dev, &plan.staging, plan.output.size(), false)?;
            Ok(Matrix::from_data(TensorData::new(data, [t, 512]), device))
        })
    }
}
fn encode(cmd: &mut w::CommandEncoder, ops: &[Dispatch]) {
    let mut pass = cmd.begin_compute_pass(&Default::default());
    for op in ops {
        pass.set_pipeline(&op.pipeline);
        pass.set_bind_group(0, &op.group, &[]);
        pass.dispatch_workgroups(op.grid.0, op.grid.1, op.grid.2);
    }
}
fn read(dev: &w::Device, staging: &Buffer, size: u64, half: bool) -> Result<Vec<f32>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    staging.map_async(w::MapMode::Read, 0..size, move |result| {
        let _ = tx.send(result);
    });
    dev.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let view = staging.get_mapped_range(0..size)?;
    let data = if half {
        view.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| half::f16::from_le_bytes(b).to_f32())
            .collect()
    } else {
        view.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    };
    drop(view);
    staging.unmap();
    Ok(data)
}

struct Builder<'a> {
    subgroup: bool,
    tile: matmul::Tile,
    dev: &'a w::Device,
    pipelines: &'a mut HashMap<String, w::ComputePipeline>,
    ops: Vec<Dispatch>,
    captures: Vec<(usize, String, Buffer, bool)>,
    trace: bool,
}
type Grid = (u32, u32, u32);
impl Builder<'_> {
    fn capture(&mut self, key: &str, i: usize, b: &Buffer, half: bool) {
        if self.trace {
            self.captures
                .push((self.ops.len(), format!("{key}{i}"), b.clone(), half));
        }
    }
    fn norm(
        &mut self,
        x: &Buffer,
        pair: &[Buffer; 2],
        out: &Buffer,
        h: bool,
        g: Grid,
        warp32: bool,
    ) -> Result<()> {
        self.kernel(
            if self.subgroup && pair[0].size() == 512 * 4 {
                include_str!("norm_sg.wgsl")
            } else if warp32 {
                include_str!("norm_nv.wgsl")
            } else {
                include_str!("norm.wgsl")
            },
            h,
            &[x, &pair[0], &pair[1], out],
            g,
        )
    }
    fn linear(
        &mut self,
        x: &Buffer,
        pair: &[Buffer; 2],
        out: &Buffer,
        shape: (usize, usize, usize),
        half: bool,
        relu: bool,
    ) -> Result<()> {
        let (t, k, n) = shape;
        if self.subgroup && half && k.is_multiple_of(16) && n.is_multiple_of(64) {
            return self.dispatch(
                ffn::shader(k, n, relu),
                &[x, &pair[0], &pair[1], out],
                ffn::grid(t, n),
            );
        }
        if half
            && matches!(self.tile, matmul::Tile::M16K16)
            && nv_gemm::supports(k, n, self.dev.limits().max_compute_workgroup_storage_size)
        {
            return self.dispatch(
                nv_gemm::shader(k, n, relu),
                &[x, &pair[0], &pair[1], out],
                nv_gemm::grid(t, n),
            );
        }
        // At 87 frames a 16-row tile launches only 48 groups for N=512.
        // Halve the row count and double the K step for these projections.
        let tile = if matches!(self.tile, matmul::Tile::M16K16)
            && half
            && n == 512
            && k.is_multiple_of(32)
        {
            matmul::Tile::M8K32
        } else {
            self.tile
        };
        self.dispatch(
            tile.shader(k, n, half, relu),
            &[x, &pair[0], &pair[1], out],
            tile.grid(t, n),
        )
    }
    fn kernel(&mut self, shader: &str, h: bool, bufs: &[&Buffer], grid: Grid) -> Result<()> {
        self.dispatch(format!("{}{shader}", prefix(h)), bufs, grid)
    }
    fn dispatch(&mut self, source: String, bufs: &[&Buffer], grid: Grid) -> Result<()> {
        let pipeline = if let Some(p) = self.pipelines.get(&source) {
            p.clone()
        } else {
            let scope = self.dev.push_error_scope(w::ErrorFilter::Validation);
            let module = self.dev.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("SANM"),
                source: w::ShaderSource::Wgsl(source.as_str().into()),
            });
            let p = self
                .dev
                .create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            if let Some(err) = pollster::block_on(scope.pop()) {
                anyhow::bail!("SANM pipeline: {err}")
            }
            self.pipelines.insert(source, p.clone());
            p
        };
        let entries = bufs
            .iter()
            .enumerate()
            .map(|(binding, b)| w::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let group = self.dev.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        self.ops.push(Dispatch {
            pipeline,
            group,
            grid,
        });
        Ok(())
    }
}

// Cover partial query/key tiles, partial warps and the next softmax scratch tier.
#[test]
#[ignore = "requires NVIDIA Vulkan FP16 with 32-lane subgroups"]
fn nvidia_attention_matches_generic() -> Result<()> {
    use sensevkoice_core::{Device, Precision};
    let gpu = sensevkoice_backend::open(&Device::Named("NVIDIA".into()), Precision::Fp16)?;
    let dev = &gpu.setup.device;
    let mut pipelines = HashMap::new();
    for t in [1u32, 2, 3, 4, 5, 6, 7, 8, 17, 87, 128, 129, 257] {
        let data: Vec<u16> = (0..t * 1536)
            .map(|i| half::f16::from_f32(((i * 71 % 251) as f32 - 125.) / 128.).to_bits())
            .collect();
        let qkv = dev.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&data),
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
        let scores = alloc(u64::from(t * t * 16), U::STORAGE);
        let att = alloc(u64::from(t * 1024), U::STORAGE | U::COPY_SRC);
        let staging = alloc(att.size(), U::MAP_READ | U::COPY_DST);
        let mut run = |nv: bool| -> Result<Vec<f32>> {
            let mut builder = Builder {
                subgroup: false,
                tile: matmul::Tile::M16K16,
                dev,
                pipelines: &mut pipelines,
                ops: vec![],
                captures: vec![],
                trace: false,
            };
            let d = t.div_ceil(16);
            let (qk, grid) = if nv {
                nvidia_qk(t)
            } else {
                (include_str!("qk.wgsl"), (d, d, 4))
            };
            builder.kernel(qk, true, &[&qkv, &scores], grid)?;
            let buffers = [&qkv, &scores, &att];
            if nv {
                builder.kernel(&nvidia_av(t as usize), true, &buffers, (4, t, 1))?;
            } else {
                builder.kernel(
                    include_str!("softmax.wgsl"),
                    false,
                    &[&scores],
                    (4 * t, 1, 1),
                )?;
                builder.kernel(
                    include_str!("av.wgsl"),
                    true,
                    &buffers,
                    (4, t.div_ceil(4), 1),
                )?;
            }
            let mut cmd = dev.create_command_encoder(&Default::default());
            encode(&mut cmd, &builder.ops);
            cmd.copy_buffer_to_buffer(&att, 0, &staging, 0, att.size());
            gpu.setup.queue.submit([cmd.finish()]);
            read(dev, &staging, att.size(), true)
        };
        let expected = run(false)?;
        let actual = run(true)?;
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(*a, b, "frames={t}, index={i}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod shader_tests;
