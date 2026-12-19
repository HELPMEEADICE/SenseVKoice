//! Resident SANM path. Keep the command buffer executable between utterances
//! of the same shape. Only the prepared features and frame IDs cross the bus.
use super::*;
use half::{f16, slice::HalfFloatSliceExt};
use runtime::{Buf, Runtime};
use std::{collections::BTreeMap, sync::Mutex};
mod idle;
mod pipeline_cache;
mod runtime;

macro_rules! spv {
    ($s:literal) => {
        ($s, &include_bytes!(concat!("spv/", $s, ".spv"))[..])
    };
    ($s:literal,$h:expr) => {
        if $h {
            (
                concat!($s, "16"),
                &include_bytes!(concat!("spv/", $s, "16.spv"))[..],
            )
        } else {
            (
                concat!($s, "32"),
                &include_bytes!(concat!("spv/", $s, "32.spv"))[..],
            )
        }
    };
}

type Pair = [Buf; 2];
struct Projection {
    w: Buf,
    b: Buf,
    scale: Option<Buf>,
    k: u32,
    n: u32,
    h: bool,
}
struct Block {
    first: Pair,
    qkv: Projection,
    out: Projection,
    taps: Buf,
    second: Pair,
    up: Projection,
    down: Projection,
}
struct Plan {
    capacity: u32,
    t: u32,
    input: Buf,
    output: Buf,
    captures: Vec<(String, Buf, bool)>,
}
struct State {
    rt: Runtime,
    resident: usize,
    plans: Vec<Plan>,
    active: usize,
}
pub(super) struct Encoder {
    state: Arc<Mutex<State>>,
    keep_alive: Option<idle::KeepAlive>,
    layers: Vec<Block>,
    after: Pair,
    tp: Pair,
    ctc: Projection,
    pub(super) subgroup: bool,
    pub(super) int8: bool,
}
pub(super) struct Checkpoint {
    pub reader: Reader,
    ctc: Vec<u8>,
}
impl Checkpoint {
    pub(super) fn open(dir: &Path, precision: Precision) -> Result<Self> {
        let half = precision == Precision::Fp16;
        let reader = Reader::open(dir, half)?;
        let mut params = Parameters {
            reader: &reader,
            buf: Vec::new(),
        };
        let len = params.get("ctc.ctc_lo.weight", &[512, VOCAB], half)?.len();
        let mut ctc = params.buf;
        ctc.truncate(len);
        Ok(Self { reader, ctc })
    }
}
struct Parameters<'a> {
    reader: &'a Reader,
    buf: Vec<u8>,
}

impl Parameters<'_> {
    fn get(&mut self, name: &str, shape: &[usize], h: bool) -> Result<&[u8]> {
        let size = if h { 2 } else { 4 };
        let vocab = shape.last() == Some(&VOCAB);
        if vocab {
            // Include the extra CTC column before reading the largest tensor.
            let rows = shape[..shape.len() - 1].iter().product::<usize>();
            let padded = rows * (VOCAB + 1) * size;
            self.buf
                .reserve_exact(padded.saturating_sub(self.buf.len()));
        }
        let (raw, ty) = self.reader.raw(name, shape, &mut self.buf)?;
        let mut len = raw.len();
        if h && ty == Dtype::F32 {
            let mut dst = vec![f16::ZERO; raw.len() / 4];
            dst.convert_from_f32_slice(
                bytemuck::try_cast_slice(raw)
                    .map_err(|_| anyhow::anyhow!("unaligned checkpoint"))?,
            );
            len /= 2;
            self.buf[..len].copy_from_slice(bytemuck::cast_slice(dst.reinterpret_cast()));
        } else {
            ensure!(h || ty == Dtype::F32, "unexpected half precision {name}");
        }
        if vocab {
            len = pad_vocab(&mut self.buf, len, size);
        }
        Ok(&self.buf[..len])
    }
}

fn pad_vocab(buf: &mut Vec<u8>, len: usize, size: usize) -> usize {
    let width = VOCAB * size;
    let rows = len / width;
    let padded = len + rows * size;
    if buf.len() < padded {
        buf.resize(padded, 0);
    }
    // Expand in reverse so the extra zero in each row never overwrites
    // unread weights. A reused scratch buffer can contain a nonzero tail.
    for i in (0..rows).rev() {
        let start = i * width;
        let dst = start + i * size;
        buf.copy_within(start..start + width, dst);
        buf[dst + width..dst + width + size].fill(0);
    }
    padded
}

fn norm(rt: &mut Runtime, r: &mut Parameters<'_>, key: &str, n: usize) -> Result<Pair> {
    Ok([
        rt.upload(r.get(&format!("{key}.weight"), &[n], false)?)?,
        rt.upload(r.get(&format!("{key}.bias"), &[n], false)?)?,
    ])
}
/// Convert staged half weights into per-channel signed byte panels.
fn pack(rt: &mut Runtime, raw: &[u8], k: usize, n: usize) -> Result<(Buf, Buf)> {
    ensure!(
        raw.len() == k * n * 2 && k.is_multiple_of(4) && n.is_multiple_of(4),
        "invalid packing shape"
    );
    let (src, offset) = rt.stage(raw)?;
    ensure!(offset % 8 == 0, "misaligned quantization input");
    let w = rt.alloc((k * n) as u64, false)?;
    let scale = rt.alloc((n * 4) as u64, false)?;
    rt.dispatch(
        "pack",
        spv!("pack"),
        [0; 3],
        [k as u32, n as u32 / 4, (offset / 8) as u32],
        [(n as u32).div_ceil(256), 1, 1],
        &[src, w, scale],
    )?;
    Ok((w, scale))
}
/// Pack directly from the upload buffer, without a second resident copy.
fn upload_weights(rt: &mut Runtime, raw: &[u8], k: usize, n: usize, half: bool) -> Result<Buf> {
    if !half || !rt.gpu.nvidia_coop() {
        return rt.upload(raw);
    }
    ensure!(
        raw.len() == k * n * 2 && k.is_multiple_of(16) && n.is_multiple_of(32),
        "invalid cooperative projection shape"
    );
    let (src, offset) = rt.stage(raw)?;
    ensure!(offset % 8 == 0, "misaligned cooperative weights");
    let w = rt.alloc(raw.len() as u64, false)?;
    rt.dispatch(
        "nv_pack",
        spv!("nv_pack"),
        [0; 3],
        [k as u32, n as u32 / 4, (offset / 8) as u32],
        [n as u32 / 32, k as u32 / 16, 1],
        &[src, w],
    )?;
    Ok(w)
}
fn projection(
    rt: &mut Runtime,
    r: &mut Parameters<'_>,
    key: &str,
    k: usize,
    n: usize,
    h: bool,
    int8: bool,
) -> Result<Projection> {
    let b = rt.upload(r.get(&format!("{key}.bias"), &[n], h)?)?;
    let raw = r.get(&format!("{key}.weight"), &[k, n], h)?;
    project_weights(rt, b, raw, k, n, h, int8)
}
fn project_weights(
    rt: &mut Runtime,
    b: Buf,
    raw: &[u8],
    k: usize,
    n: usize,
    h: bool,
    int8: bool,
) -> Result<Projection> {
    let n = n.next_multiple_of(4);
    let (w, scale) = if int8 {
        let (w, scale) = pack(rt, raw, k, n)?;
        (w, Some(scale))
    } else {
        (upload_weights(rt, raw, k, n, h)?, None)
    };
    Ok(Projection {
        w,
        b,
        scale,
        k: k as u32,
        n: n as u32,
        h,
    })
}
fn intel(g: &Gpu) -> bool {
    g.precision == Precision::Fp16
        && g.supports_intel_subgroups()
        && std::env::var_os("SVK_WIDE_ACCUM").is_none()
}
// Workers first compile shared projections. If the checkpoint is still
// uploading they can take shape-specific jobs, including the attention
// buckets spanning the default 30-second segment. Dispatch still selects
// the exact same shader and constants for the actual frame count.
fn nvidia_pipelines(gpu: &Gpu) -> (Vec<runtime::Job>, Vec<runtime::Job>) {
    let limits = gpu.properties.limits;
    if !gpu.nvidia_tiles()
        || gpu.subgroup != 32
        || limits.max_compute_shared_memory_size < 18432
        || limits.max_compute_work_group_invocations < 256
        || limits.max_compute_work_group_size[0] < 256
    {
        return Default::default();
    }
    let z = [0; 3];
    let buckets = [128, 256, 512];
    let mut variants = Vec::new();
    if gpu.precision == Precision::Fp32 {
        if limits.max_compute_shared_memory_size >= 36 * 1024 {
            for shader in [spv!("nv_fp32_128x32"), spv!("nv_fp32_128x16")] {
                variants.extend([(shader, [128, 384, 0]), (shader, [128, 512, 1])]);
            }
        }
        variants.extend(buckets.map(|n| (spv!("warp32"), [n, 0, 0])));
        // Eight-row tiles require K divisible by 32. The 560-wide first
        // layer always uses gemm32, including for short utterances.
        variants.extend([[128, 384, 0], [128, 512, 1]].map(|s| (spv!("nv32"), s)));
        let jobs = vec![
            (spv!("gemm32"), [140, 384, 0]),
            (spv!("nv32"), [128, 128, 0]),
            (spv!("gemm32"), [128, 6264, 0]),
            (spv!("nv_sparse"), z),
            (spv!("norm32"), z),
            (spv!("qk32"), z),
            (spv!("nv_active"), z),
            (spv!("fsmn_residual32"), z),
            (spv!("nv_norm32"), z),
            (spv!("top32"), z),
        ];
        return (jobs, variants);
    }
    let mut jobs = vec![
        // The FFN in layer 49 stays FP32 even with cooperative matrices.
        (spv!("gemm32"), [128, 512, 1]),
        (spv!("nv32"), [512, 128, 2]),
        (spv!("norm16"), z),
        (spv!("norm32"), z),
        (spv!("fsmn_residual16"), z),
        (spv!("nv_norm16"), z),
        (spv!("top16"), z),
    ];
    variants.extend([
        (spv!("nv_medium"), z),
        (spv!("nv_short"), z),
        (spv!("qk16"), z),
    ]);
    variants.extend(buckets.map(|n| (spv!("warp16"), [n, 0, 0])));
    variants.push((spv!("nv_tiny"), z));
    if gpu.nvidia_coop() {
        let projections = [
            (spv!("nv_coop32"), [140, 384, 0]),
            (spv!("nv_coop16"), [128, 128, 0]),
            (spv!("nv_coop32"), [128, 384, 0]),
            (spv!("nv_coop32"), [128, 512, 1]),
            (spv!("nv_coop16"), [512, 128, 2]),
            (spv!("nv_coop32"), [128, 6264, 0]),
        ];
        // Under 16 frames the panel shader uses the same specializations.
        variants.extend(projections.map(|(_, spec)| (spv!("nv_panel"), spec)));
        jobs.extend(projections);
    }
    (jobs, variants)
}
// A full warp spans 128 columns. Double the tile height once there are
// enough rows to keep the GPU busy while reusing each weight twice.
fn nvidia_wide(gpu: &Gpu, t: u32) -> Option<(runtime::Shader, u32)> {
    if !gpu.nvidia_tiles()
        || gpu.precision != Precision::Fp32
        || t <= 32
        || gpu.properties.limits.max_compute_shared_memory_size < 36 * 1024
    {
        return None;
    }
    Some(if t <= 112 {
        (spv!("nv_fp32_128x16"), 16)
    } else {
        (spv!("nv_fp32_128x32"), 32)
    })
}

impl Encoder {
    pub(super) fn load(checkpoint: Checkpoint, gpu: Arc<Gpu>, int8: bool) -> Result<Self> {
        let h = gpu.precision == Precision::Fp16;
        let subgroup = intel(&gpu);
        ensure!(
            !int8 || (subgroup && gpu.supports_intel_int8()),
            "INT8 requires Intel FP16 subgroups and Vulkan integer dot products"
        );
        let mut rt = Runtime::with_cache(gpu.clone(), pipeline_cache::Store::for_gpu(&gpu))?;
        let (jobs, variants) = nvidia_pipelines(&gpu);
        // SAFETY: read_weights only uploads into this runtime and never
        // destroys or replaces its pipeline layout, device or cache.
        let (layers, after, tp, ctc) = unsafe {
            rt.with_precompile(&jobs, &variants, |rt| {
                Self::read_weights(rt, checkpoint, h, int8)
            })?
        };
        let integrated = gpu.properties.device_type == ash::vk::PhysicalDeviceType::INTEGRATED_GPU;
        let window = (subgroup && integrated).then(idle::window).flatten();
        if window.is_some() {
            rt.enable_keep_alive()?;
        }
        let state = Arc::new(Mutex::new(State {
            resident: rt.count(),
            rt,
            plans: Vec::new(),
            active: 0,
        }));
        let keep_alive = window
            .map(|duration| idle::KeepAlive::start(state.clone(), duration))
            .transpose()?;
        Ok(Self {
            state,
            keep_alive,
            layers,
            after,
            tp,
            ctc,
            subgroup,
            int8,
        })
    }
    fn read_weights(
        rt: &mut Runtime,
        checkpoint: Checkpoint,
        h: bool,
        int8: bool,
    ) -> Result<(Vec<Block>, Pair, Pair, Projection)> {
        rt.start_upload()?;
        let r = &mut Parameters {
            reader: &checkpoint.reader,
            buf: Vec::new(),
        };
        // Consume the largest tensor before allocating the layer scratch.
        let b = rt.upload(r.get("ctc.ctc_lo.bias", &[VOCAB], h)?)?;
        let ctc = project_weights(rt, b, &checkpoint.ctc, 512, VOCAB, h, int8)?;
        drop(checkpoint.ctc);
        let mut layers = Vec::with_capacity(70);
        for i in 0..70 {
            let p = match i {
                0 => "encoder.encoders0.0".into(),
                1..=49 => format!("encoder.encoders.{}", i - 1),
                _ => format!("encoder.tp_encoders.{}", i - 50),
            };
            let k = if i == 0 { 560 } else { 512 };
            let fp = h && i != 49;
            let q = int8 && matches!(i,20..=39|41..=49|60..=69);
            layers.push(Block {
                first: norm(rt, r, &format!("{p}.norm1"), k)?,
                qkv: projection(rt, r, &format!("{p}.self_attn.linear_q_k_v"), k, 1536, h, q)?,
                out: projection(rt, r, &format!("{p}.self_attn.linear_out"), 512, 512, h, q)?,
                taps: rt.upload(r.get(
                    &format!("{p}.self_attn.fsmn_block.weight"),
                    &[11, 512],
                    h,
                )?)?,
                second: norm(rt, r, &format!("{p}.norm2"), 512)?,
                up: projection(
                    rt,
                    r,
                    &format!("{p}.feed_forward.w_1"),
                    512,
                    2048,
                    fp,
                    q && fp,
                )?,
                down: projection(
                    rt,
                    r,
                    &format!("{p}.feed_forward.w_2"),
                    2048,
                    512,
                    fp,
                    q && fp,
                )?,
            });
        }
        let after = norm(rt, r, "encoder.after_norm", 512)?;
        let tp = norm(rt, r, "encoder.tp_norm", 512)?;

        rt.end_upload()?;
        Ok((layers, after, tp, ctc))
    }
    pub(super) fn reserved(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rt
            .reserved()
    }
    pub(super) fn bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rt
            .bytes()
    }
    fn record(
        &self,
        rt: &mut Runtime,
        t: u32,
        trace: bool,
        logits: bool,
        profile: bool,
        (slot, resident): (usize, usize),
    ) -> Result<Plan> {
        rt.begin_slot(profile, slot, resident)?;
        let h = self.ctc.h;
        let row = t as u64 * 512 * 4;
        // Default streaming emits a new partial every 800 ms up to 10 s.
        // A shared short-utterance arena avoids allocating a full graph on
        // every partial. Neither dispatch dimensions nor input lengths round up.
        let capacity = if trace || logits || profile {
            t
        } else {
            t.max(176)
        };
        let alloc = |rt: &mut Runtime, unit: u64, host: bool| -> Result<Buf> {
            let mut b = rt.alloc(capacity as u64 * unit, host)?;
            b.size = t as u64 * unit;
            Ok(b)
        };
        let input = alloc(rt, 560 * 4, true)?;
        let x = alloc(rt, 2048, false)?;
        let tp = alloc(rt, 2048, false)?;
        let normed = alloc(rt, 560 * 4, false)?;
        let qkv = alloc(rt, if h { 3072 } else { 6144 }, false)?;
        let mut scores = alloc(rt, 16 * capacity as u64, false)?;
        scores.size = 16 * t as u64 * t as u64;
        let att = alloc(rt, 2048, false)?;
        let context = alloc(rt, 2048, false)?;
        let memory = trace.then(|| alloc(rt, 2048, false)).transpose()?;
        // Sparse FP16 contraction loads whole eight-frame tiles. A
        // 4096-byte half row fits the existing FP32 arena for t >= 4.
        let mut wide = rt.alloc(u64::from(capacity.max(4)) * 8192, false)?;
        wide.size = u64::from(t.max(4)) * 8192;
        let quant = if self.int8 {
            Some([alloc(rt, 2048, false)?, alloc(rt, 4, false)?])
        } else {
            None
        };
        let params = [t, 0, 0];
        let grid = [t, 1, 1];
        let mut captures = vec![];
        let mut capture = |rt: &mut Runtime, name: String, b: Buf, half: bool| -> Result<()> {
            if trace {
                let bytes = if half { row / 2 } else { row };
                let host = rt.alloc(bytes, true)?;
                rt.copy(b, host, 0, bytes);
                captures.push((name, host, half));
            }
            Ok(())
        };
        let linear = Linear {
            t,
            subgroup: self.subgroup,
            quant,
        };
        let intel_sg = rt.gpu.supports_intel_subgroups();
        let intel_fp32 = intel_sg && !h;
        let interleave = self.subgroup && rt.gpu.subgroup_f16;
        // These reductions keep the original tree for 512-wide rows.
        // Leave the first 560-wide input and mixed precision overrides alone.
        let intel_norm = self.subgroup || intel_fp32;
        let warp = rt.gpu.nvidia_tiles() && rt.gpu.subgroup == 32;
        // Compile any missing wide projections alongside attention.
        let attention_bucket = [t.next_power_of_two().max(128), 0, 0];
        if warp && let Some((shader, _)) = nvidia_wide(&rt.gpu, t) {
            rt.prepare_shape(
                [(shader, [128, 384, 0]), (shader, [128, 512, 1])],
                (spv!("warp32"), attention_bucket),
            )?;
        }
        let mut pending_residual = false;
        rt.clear(x);
        for (i, b) in self.layers.iter().enumerate() {
            if i == 50 {
                rt.dispatch(
                    "after_norm",
                    if self.subgroup {
                        spv!("intel_norm", false)
                    } else {
                        spv!("norm", false)
                    },
                    [0; 3],
                    [t, 128, 0],
                    grid,
                    &[x, self.after[0], self.after[1], tp],
                )?;
            }
            let dst = if i < 50 { x } else { tp };
            let src = if i == 0 { input } else { dst };
            let bindings = [src, b.first[0], b.first[1], normed, att];
            rt.dispatch(
                "norm1",
                if pending_residual {
                    spv!("intel_norm_residual16")
                } else if intel_norm && i > 0 {
                    spv!("intel_norm", h)
                } else if warp && i > 0 {
                    spv!("nv_norm", h)
                } else {
                    spv!("norm", h)
                },
                [0; 3],
                [
                    t,
                    b.qkv.k / 4,
                    u32::from((interleave || intel_fp32) && i > 0 && b.qkv.scale.is_none()),
                ],
                grid,
                &bindings[..if pending_residual { 5 } else { 4 }],
            )?;
            if pending_residual {
                capture(rt, format!("layer{}", i - 1), src, false)?;
                pending_residual = false;
            }
            linear.run(rt, "qkv", normed, &b.qkv, qkv, None)?;
            let short = warp && h && t <= 192;
            let medium = short && t > 128;
            if short && t <= 32 {
                rt.dispatch(
                    "short_attention",
                    spv!("nv_tiny"),
                    [0; 3],
                    params,
                    [4, t, 1],
                    &[qkv, att],
                )?;
            } else {
                rt.dispatch(
                    "qk",
                    if intel_sg {
                        spv!("intel_qk", h)
                    } else if short {
                        spv!("nv_short")
                    } else {
                        spv!("qk", h)
                    },
                    [0; 3],
                    [t, 0, u32::from(interleave && b.qkv.scale.is_none())],
                    [
                        t.div_ceil(if short { 8 } else { 16 }),
                        t.div_ceil(if short || intel_sg { 8 } else { 16 }),
                        4,
                    ],
                    &[qkv, scores],
                )?;
                if intel_sg {
                    // Bucket by 32 keys to limit pipeline variants. Above 192
                    // frames keep the streaming version to bound register use.
                    let (shader, spec) = if t <= 192 {
                        (spv!("soft_local"), [t.div_ceil(32) * 4, 0, 0])
                    } else {
                        (spv!("softmax"), [0; 3])
                    };
                    rt.dispatch("softmax", shader, spec, params, [4 * t, 1, 1], &[scores])?;
                    rt.dispatch(
                        "av",
                        spv!("intel_av", h),
                        [0; 3],
                        params,
                        [8, t.div_ceil(8), 1],
                        &[qkv, scores, att],
                    )?;
                } else {
                    rt.dispatch(
                        "softmax_av",
                        if medium {
                            spv!("nv_medium")
                        } else if warp {
                            spv!("warp", h)
                        } else {
                            spv!("av", h)
                        },
                        // Preserve every key. Bucket the shared softmax row so short
                        // utterances can keep more warps resident on the SM.
                        if warp && !medium {
                            attention_bucket
                        } else {
                            [0; 3]
                        },
                        params,
                        [4, t, 1],
                        &[qkv, scores, att],
                    )?;
                }
            }
            linear.run(rt, "output", att, &b.out, context, None)?;
            capture(rt, format!("attention{i}"), context, h)?;
            // Only diagnostics consume the separate FP32 convolution result.
            if let Some(memory) = memory {
                rt.dispatch(
                    "fsmn",
                    spv!("fsmn", h),
                    [0; 3],
                    params,
                    grid,
                    &[qkv, b.taps, context, dst, memory],
                )?;
                capture(rt, format!("fsmn{i}"), memory, false)?;
            } else {
                rt.dispatch(
                    "fsmn",
                    spv!("fsmn_residual", h),
                    [0; 3],
                    params,
                    grid,
                    &[qkv, b.taps, context, dst],
                )?;
            }
            let sparse_ffn = intel_fp32 || (interleave && b.up.h && b.up.scale.is_none());
            rt.dispatch(
                "norm2",
                if intel_norm {
                    spv!("intel_norm", b.up.h)
                } else if warp && (!h || b.up.h) {
                    spv!("nv_norm", b.up.h)
                } else {
                    spv!("norm", b.up.h)
                },
                [0; 3],
                [t, 128, u32::from(sparse_ffn)],
                grid,
                &[dst, b.second[0], b.second[1], normed],
            )?;
            if sparse_ffn {
                // Both projections share the same precision and quantization.
                // FSMN has consumed context. Reuse it for 512 mask words per
                // eight frames (2048 * ceil(t/8) bytes fits even at t = 1).
                let tiles = t.div_ceil(8);
                rt.dispatch(
                    "ffn_up_relu",
                    if h {
                        spv!("sparse_up")
                    } else {
                        spv!("sparse_up32")
                    },
                    if h { [0; 3] } else { [128, 512, 1] },
                    params,
                    if h {
                        [64, t.div_ceil(16), 1]
                    } else {
                        [32, tiles, 1]
                    },
                    &[normed, b.up.w, b.up.b, wide, context],
                )?;
                rt.dispatch(
                    "ffn_down",
                    if h {
                        spv!("sparse_down")
                    } else {
                        spv!("sparse_down32")
                    },
                    [0; 3],
                    params,
                    [8, tiles, 1],
                    &[wide, b.down.w, b.down.b, att, context],
                )?;
                // Let the next layer's norm read the rounded FP16 FFN
                // output from att and update the FP32 residual in place.
                // The stage boundaries have separate normalization passes.
                if h && i != 49 && i + 1 < self.layers.len() {
                    pending_residual = true;
                } else {
                    rt.dispatch(
                        "residual",
                        spv!("add", h),
                        [0; 3],
                        params,
                        grid,
                        &[att, dst],
                    )?;
                }
            } else {
                linear.run(rt, "ffn_up_relu", normed, &b.up, wide, None)?;
                if warp
                    && !h
                    && t >= 2
                    && rt.gpu.properties.limits.max_compute_work_group_invocations >= 256
                    && rt.gpu.properties.limits.max_compute_work_group_size[0] >= 256
                {
                    // After FSMN, QKV can hold one aligned active-channel list
                    // per row pair: 2052 * ceil(t / 2) <= 1536 * t for t >= 2.
                    let pairs = t.div_ceil(2);
                    rt.dispatch(
                        "ffn_active",
                        spv!("nv_active"),
                        [0; 3],
                        params,
                        [pairs, 1, 1],
                        &[wide, qkv],
                    )?;
                    rt.dispatch(
                        "ffn_down",
                        spv!("nv_sparse"),
                        [0; 3],
                        params,
                        [8, pairs, 1],
                        &[wide, b.down.w, b.down.b, qkv, dst],
                    )?;
                } else {
                    linear.run(rt, "ffn_down", wide, &b.down, att, Some(dst))?;
                }
            }
            if !pending_residual {
                capture(rt, format!("layer{i}"), dst, false)?;
            }
        }
        rt.dispatch(
            "tp_norm",
            spv!("norm", h),
            [0; 3],
            [t, 128, 0],
            grid,
            &[tp, self.tp[0], self.tp[1], normed],
        )?;
        capture(rt, "tp_norm".into(), normed, h)?;
        let y = alloc(rt, 25056 * if h { 2 } else { 4 }, false)?;
        linear.run(rt, "ctc", normed, &self.ctc, y, None)?;
        let output = if logits {
            let host = rt.alloc(y.size, true)?;
            rt.copy(y, host, 0, y.size);
            host
        } else {
            let ids = alloc(rt, 4, true)?;
            rt.dispatch("argmax", spv!("top", h), [0; 3], params, grid, &[y, ids])?;
            ids
        };
        rt.finish()?;
        Ok(Plan {
            capacity,
            t,
            input,
            output,
            captures,
        })
    }
    pub(super) fn run(
        &self,
        input: &[f32],
        trace: Option<&mut Trace<'_>>,
        logits: bool,
    ) -> Result<Output> {
        let t = input.len() / 560;
        ensure!(
            (1..=2048).contains(&t) && t * 560 == input.len(),
            "invalid Vulkan input shape"
        );
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan state poisoned"))?;
        let State {
            rt,
            resident,
            plans,
            active,
        } = &mut *state;
        let t = t as u32;
        let cache = !logits && trace.is_none();
        // A plan owns its command buffer and descriptor sets, but shares all
        // intermediate storage with the largest recording. Execution is fenced
        // and serialized. Diagnostics require extra allocations and run alone.
        if !cache || rt.profile || plans.first().is_some_and(|p| p.t == 0 || t > p.capacity) {
            plans.clear();
        }
        if let Some(slot) = plans.iter().position(|p| p.t == t) {
            *active = slot;
            rt.select(slot);
        } else {
            if plans.is_empty() {
                rt.truncate(*resident);
            }
            // Streaming utterances share partial lengths but have different
            // endings. Keep the hot partials when a new ending fills the cache.
            *active = if plans.len() == runtime::PLAN_COUNT {
                rt.least_recent()
            } else {
                plans.len()
            };
            let mut p =
                match self.record(rt, t, trace.is_some(), logits, false, (*active, *resident)) {
                    Ok(p) => p,
                    Err(e) => {
                        plans.clear();
                        return Err(e);
                    }
                };
            if !cache {
                p.t = 0;
            }
            if *active == plans.len() {
                plans.push(p);
            } else {
                // Slot zero records the actual shared allocation size even
                // when replaced by a shorter utterance.
                p.capacity = plans[0].capacity;
                plans[*active] = p;
            }
        }
        let p = &plans[*active];
        rt.write(p.input, 0, bytemuck::cast_slice(input))?;
        rt.submit()?;
        if logits {
            // Copy diagnostic captures before invoking user code. A callback may
            // re-enter the model, replace the recording, or return an error.
            let mut captures = Vec::with_capacity(p.captures.len());
            for (name, b, h) in &p.captures {
                captures.push((name.clone(), read_float(rt, *b, *h)?));
            }
            let mut result = read_float(rt, p.output, self.ctc.h)?;
            plans.clear();
            rt.truncate(*resident);
            drop(state);
            // Remove the single padded vocabulary lane in place.
            for i in 1..t as usize {
                let offset = i * (VOCAB + 1);
                result.copy_within(offset..offset + VOCAB, i * VOCAB);
            }
            result.truncate(t as usize * VOCAB);
            if let Some(f) = trace {
                for (name, row) in captures {
                    f(&name, &row)?;
                }
                f("logits", &result)?;
            }
            Ok(Output::Logits(result))
        } else {
            let data = rt.read(p.output, p.output.size as usize)?;
            let ids: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b) as usize)
                .collect();
            ensure!(
                ids.iter().all(|&id| id < VOCAB),
                "invalid token or nonfinite logits"
            );
            if let Some(worker) = &self.keep_alive {
                worker.arm();
            }
            Ok(Output::Ids(ids))
        }
    }
    pub(super) fn measure(&self) -> Result<BTreeMap<&'static str, f64>> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan state poisoned"))?;
        let State {
            rt,
            resident,
            plans,
            active,
        } = &mut *state;
        if rt.profile && !plans.is_empty() {
            rt.submit()?;
            return rt.timings();
        }
        let old = plans
            .get(*active)
            .filter(|p| p.t > 0)
            .context("run predict before profiling")?;
        let input = rt.read(old.input, old.input.size as usize)?;
        let t = old.t;
        plans.clear();
        *active = 0;
        rt.truncate(*resident);
        let p = self.record(rt, t, false, false, true, (0, *resident))?;
        rt.write(p.input, 0, &input)?;
        plans.push(p);
        rt.submit()?;
        rt.timings()
    }
}
fn read_float(rt: &Runtime, b: Buf, h: bool) -> Result<Vec<f32>> {
    let raw = rt.read(b, b.size as usize)?;
    Ok(if h {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|v| f16::from_le_bytes(*v).to_f32())
            .collect()
    } else {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect()
    })
}
struct Linear {
    t: u32,
    subgroup: bool,
    quant: Option<Pair>,
}
impl Linear {
    fn run(
        &self,
        rt: &mut Runtime,
        label: &'static str,
        x: Buf,
        p: &Projection,
        y: Buf,
        residual: Option<Buf>,
    ) -> Result<()> {
        let t = self.t;
        let narrow_sg = self.subgroup && p.h && p.n.is_multiple_of(64);
        let sg = rt.gpu.supports_intel_subgroups();
        let mode = if p.n == 2048 {
            1
        } else if residual.is_some() && !sg {
            2
        } else {
            0
        };
        let spec = [p.k / 4, p.n / 4, mode];
        let params = [t, 0, 0];
        let groups = p.n.div_ceil(64);
        // intel.comp swaps the grid axes for the vocabulary projection.
        let subgroup_grid = if p.n > 2048 && p.scale.is_none() {
            [t.div_ceil(8), groups, 1]
        } else {
            [groups, t.div_ceil(8), 1]
        };
        if let Some(cols) = p.scale {
            let [words, rows] = self.quant.context("quantization scratch")?;
            rt.dispatch(
                "quantize",
                spv!("quant"),
                [p.k / 4, 0, 0],
                [t, p.k / 4, 0],
                [t, 1, 1],
                &[x, words, rows],
            )?;
            // A four-row tile exposes more parallel work for a small
            // number of 512-channel outputs. Longer inputs reuse each
            // packed weight across eight rows.
            let narrow = p.n == 512 && t <= 48;
            rt.dispatch(
                label,
                if narrow {
                    spv!("dot4")
                } else if p.n == 512 {
                    spv!("dot_single")
                } else {
                    spv!("dot8")
                },
                spec,
                params,
                if narrow {
                    [groups, t.div_ceil(4), 1]
                } else {
                    subgroup_grid
                },
                &[words, p.w, p.b, y, rows, cols],
            )?;
        } else if sg {
            rt.dispatch(
                label,
                if !p.h && p.k == 512 && matches!(p.n, 512 | 1536) {
                    // FP32 attention output and all but the first QKV have
                    // channel-major inputs. The CTC input remains row-major.
                    spv!("compact32")
                } else if narrow_sg && rt.gpu.subgroup_f16 {
                    // QKV and both FFN stages use the compact channel-major
                    // kernel. Only attention output can use paired row loads.
                    if t <= 96 || p.n != 512 || p.k != 512 {
                        spv!("compact")
                    } else {
                        spv!("direct")
                    }
                } else if narrow_sg {
                    spv!("intel")
                } else {
                    spv!("wide", p.h)
                },
                spec,
                params,
                subgroup_grid,
                &[x, p.w, p.b, y],
            )?;
        } else if p.h && rt.gpu.nvidia_coop() && t < 16 {
            rt.dispatch(
                label,
                spv!("nv_panel"),
                spec,
                params,
                [p.n / 8, t.div_ceil(4), 1],
                &[x, p.w, p.b, y, residual.unwrap_or(x)],
            )?;
        } else if p.h && rt.gpu.nvidia_coop() {
            // The 512-column projections need more independent warps.
            // Wider projections reuse each 16x16 input tile four times.
            let (shader, cols) = if p.n == 512 {
                (spv!("nv_coop16"), 16)
            } else {
                (spv!("nv_coop32"), 32)
            };
            rt.dispatch(
                label,
                shader,
                spec,
                params,
                [p.n / cols, t.div_ceil(16), 1],
                &[x, p.w, p.b, y, residual.unwrap_or(x)],
            )?;
        } else if p.k == 512
            && matches!(p.n, 1536 | 2048)
            && let Some((shader, rows)) = nvidia_wide(&rt.gpu, t)
        {
            rt.dispatch(
                label,
                shader,
                spec,
                params,
                [p.n / 128, t.div_ceil(rows), 1],
                &[x, p.w, p.b, y, residual.unwrap_or(x)],
            )?;
        } else {
            // At 81..=104 frames the wide projections have only 6-7 row
            // groups. Eight-row tiles improve occupancy here, but repeat
            // weight loads on longer sequences. Keep 16 rows for the CTC.
            let short = (t <= 32 && (p.h || rt.gpu.precision == Precision::Fp32))
                || (p.h && (81..=104).contains(&t));
            let narrow = rt.gpu.nvidia_tiles()
                && (p.n == 512 || (short && p.n <= 2048))
                && p.k.is_multiple_of(32)
                && rt.gpu.properties.limits.max_compute_shared_memory_size >= 18432;
            rt.dispatch(
                label,
                if narrow {
                    spv!("nv", p.h)
                } else {
                    spv!("gemm", p.h)
                },
                spec,
                params,
                [groups, t.div_ceil(if narrow { 8 } else { 16 }), 1],
                &[x, p.w, p.b, y, residual.unwrap_or(x)],
            )?;
        }
        // Keep the half projection store before adding the FP32 residual.
        // A register-only cast can change rounding on Intel drivers.
        if let Some(dst) = residual
            && sg
        {
            rt.dispatch(
                "residual",
                spv!("add", p.h),
                [0; 3],
                params,
                [t, 1, 1],
                &[y, dst],
            )?;
        }
        Ok(())
    }
}
/// Time a resident all-ones projection, verifying every output after timing.
pub fn vulkan_gemm(
    gpu: Arc<Gpu>,
    m: usize,
    k: usize,
    n: usize,
    iterations: usize,
) -> Result<Vec<f64>> {
    ensure!(
        (1..=2048).contains(&m)
            && matches!(
                (k, n),
                (560, 1536) | (512, 512 | 1536 | 2048 | 25056) | (2048, 512)
            )
            && (1..=100000).contains(&iterations),
        "unsupported projection"
    );
    let h = gpu.precision == Precision::Fp16;
    let linear = Linear {
        t: m as u32,
        subgroup: intel(&gpu),
        quant: None,
    };
    let mut rt = Runtime::new(gpu)?;
    rt.start_upload()?;
    let ones = |len| {
        if h {
            bytemuck::cast_slice(&vec![f16::ONE.to_bits(); len]).to_vec()
        } else {
            bytemuck::cast_slice(&vec![1f32; len]).to_vec()
        }
    };
    let x = rt.upload(&ones(m * k))?;
    let w = upload_weights(&mut rt, &ones(k * n), k, n, h)?;
    let b = rt.upload(&vec![0; n * if h { 2 } else { 4 }])?;
    rt.end_upload()?;
    let y = rt.alloc((m * n * if h { 2 } else { 4 }) as u64, false)?;
    rt.begin(false)?;
    linear.run(
        &mut rt,
        "gemm",
        x,
        &Projection {
            w,
            b,
            scale: None,
            k: k as u32,
            n: n as u32,
            h,
        },
        y,
        None,
    )?;
    rt.finish()?;
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = std::time::Instant::now();
        rt.submit()?;
        samples.push(start.elapsed().as_secs_f64() * 1000.);
    }
    let host = rt.alloc(y.size, true)?;
    rt.begin(false)?;
    rt.copy(y, host, 0, y.size);
    rt.finish()?;
    rt.submit()?;
    ensure!(
        read_float(&rt, host, h)?.iter().all(|&v| v == k as f32),
        "incorrect projection"
    );
    Ok(samples)
}

#[cfg(test)]
mod tests;
