//! Pipelined NVIDIA FP16 projections with FP32 accumulation. Alternate two
//! independent shared tiles so the next tile can load while the current one
//! is being consumed. One barrier per tile covers both reads and writes.
use std::fmt::Write;

fn rows(n: usize) -> usize {
    if n == 512 { 2 } else { 4 }
}

// Use a single warp on narrow projections. At 87 frames this spreads the
// same 176 warps across 176 independent groups instead of 88 barrier pairs.
fn width(n: usize) -> usize {
    16 * rows(n)
}

// Each slot holds one vec4f of A and four vec4f of B per invocation.
// K must contain complete pairs of tiles. The first 560-wide projection stays generic.
pub(super) fn supports(k: usize, n: usize, shared_bytes: u32) -> bool {
    let required = (width(n) * 2 * 5 * 16) as u32;
    matches!((k, n), (512, 512 | 1536 | 2048 | 25056) | (2048, 512)) && shared_bytes >= required
}

pub(super) fn grid(t: usize, n: usize) -> (u32, u32, u32) {
    (
        n.div_ceil(width(n)) as u32,
        t.div_ceil(4 * rows(n)) as u32,
        1,
    )
}

pub(super) fn shader(k: usize, n: usize, relu: bool) -> String {
    generate(k, n, relu, false)
}

pub(super) fn down_residual() -> String {
    generate(2048, 512, false, true)
}

fn generate(k: usize, n: usize, relu: bool, residual: bool) -> String {
    let rows = rows(n);
    let tile = 4 * rows;
    let lanes = width(n);
    let cols = lanes / 4;
    let step = 4; // vec4 values per row of A in both tile shapes
    debug_assert!(k.is_multiple_of(8 * step) && n.is_multiple_of(4));
    let mut s = format!(
        r#"
enable f16;
const K4 = {k4}u;
const N4 = {n4}u;
@group(0) @binding(0) var<storage, read> a: array<vec4h>;
@group(0) @binding(1) var<storage, read> b: array<vec4h>;
@group(0) @binding(2) var<storage, read> bias: array<vec4h>;
@group(0) @binding(3) var<storage, read_write> c: array<{output}>;
var<workgroup> lhs: array<vec4f, {lhs_len}>;
var<workgroup> rhs: array<vec4f, {vectors}>;

@compute @workgroup_size({cols}, 4)
fn main(@builtin(global_invocation_id) id: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
        @builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_index) lane: u32) {{
    let i = id.y * {rows}u;
    let j = id.x;
    let m = arrayLength(&a) / K4;
    let ai = min(wid.y * {tile}u + lane / {step}u, m - 1u) * K4 + lane % {step}u;
    let bj = lid.y * N4 + {column};
"#,
        output = if residual { "vec4f" } else { "vec4h" },
        // All invocations must reach the barriers, including the CTC tail.
        column = if n.is_multiple_of(lanes) {
            "j"
        } else {
            "min(j, N4 - 1u)"
        },
        k4 = k / 4,
        n4 = n / 4,
        lhs_len = 2 * lanes,
        vectors = step * 2 * lanes,
    );
    for r in 0..rows {
        writeln!(s, "    var acc{r} = vec4f(0.0);").unwrap();
    }
    // Prime slot 0. All invocations including tail rows participate in staging.
    s += "    lhs[lane] = vec4f(a[ai]);\n";
    for u in 0..step {
        writeln!(
            s,
            "    rhs[lane + {}u] = vec4f(b[bj + {}u * N4]);",
            u * lanes,
            u * 4
        )
        .unwrap();
    }
    writeln!(s, "    for (var h = 0u; h < K4; h += {}u) {{", 2 * step).unwrap();
    for slot in 0..2 {
        // Clamp the speculative last prefetch to the final complete tile.
        let off = (slot + 1) * step;
        let other = 1 - slot;
        writeln!(
            s,
            "        {{\n        let next = min(h + {off}u, K4 - {step}u);"
        )
        .unwrap();
        s += "        let next_a = a[ai + next];\n";
        for u in 0..step {
            writeln!(
                s,
                "        let next_b{u} = b[bj + (next + {u}u) * 4u * N4];"
            )
            .unwrap();
        }
        s += "        workgroupBarrier();\n";
        for u in 0..step {
            s += "        {\n";
            for r in 0..rows {
                let off = slot * lanes + step * r + u;
                writeln!(s, "            let a{r} = lhs[lid.y * {cols}u + {off}u];").unwrap();
            }
            for (p, lane) in ["x", "y", "z", "w"].iter().enumerate() {
                let off = slot * lanes * step + u * lanes + p * cols;
                writeln!(s, "            let b{p} = rhs[lid.x + {off}u];").unwrap();
                for r in 0..rows {
                    writeln!(
                        s,
                        "            acc{r} = fma(vec4f(a{r}.{lane}), b{p}, acc{r});"
                    )
                    .unwrap();
                }
            }
            s += "        }\n";
        }
        writeln!(s, "        lhs[lane + {}u] = vec4f(next_a);", other * lanes).unwrap();
        for u in 0..step {
            writeln!(
                s,
                "        rhs[lane + {}u] = vec4f(next_b{u});",
                (other * step + u) * lanes
            )
            .unwrap();
        }
        s += "        }\n";
    }
    s += "    }\n";
    if !n.is_multiple_of(lanes) {
        s += "    if (j >= N4) { return; }\n";
    }
    s += "    let beta = vec4f(bias[j]);\n";
    for r in 0..rows {
        let v = if relu {
            format!("max(acc{r} + beta, vec4f(0.0))")
        } else {
            format!("acc{r} + beta")
        };
        // Preserve the FP16 rounding of the original intermediate buffer.
        let store = if residual {
            format!("+= vec4f(vec4h({v}))")
        } else {
            format!("= vec4h({v})")
        };
        writeln!(
            s,
            "    if (i + {r}u < m) {{ c[(i + {r}u) * N4 + j] {store}; }}"
        )
        .unwrap();
    }
    s += "}\n";
    s
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use sensevkoice_core::{Device, Precision};

    #[test]
    fn tile_limits() {
        assert_eq!(grid(87, 512), (16, 11, 1));
        assert_eq!(grid(87, 1536), (24, 6, 1));
        assert!(supports(512, 2048, 10240));
        assert!(!supports(512, 2048, 10239));
        assert!(supports(2048, 512, 5120));
        assert!(!supports(2048, 512, 5119));
        assert!(!supports(560, 1536, 32768));
        assert!(supports(512, 25056, 32768));
        assert_eq!(grid(87, 25056), (392, 6, 1));
    }

    #[test]
    #[ignore = "requires NVIDIA Vulkan FP16 and 10 KiB shared memory"]
    fn nvidia_pipelined_projections() -> Result<()> {
        let gpu = sensevkoice_backend::open(&Device::Named("NVIDIA".into()), Precision::Fp16)?;
        let dev = &gpu.setup.device;
        let mut pipelines = HashMap::new();
        let upload = |len: usize, stride: usize| {
            let data: Vec<_> = (0..len)
                .map(|i| half::f16::from_f32(((i * stride % 251) as f32 - 125.) / 127.).to_bits())
                .collect();
            dev.create_buffer_init(&w::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&data),
                usage: U::STORAGE,
            })
        };
        let m = 17;
        for (k, n) in [
            (512, 1536),
            (512, 512),
            (512, 2048),
            (2048, 512),
            (512, 25056),
        ] {
            assert!(supports(
                k,
                n,
                dev.limits().max_compute_workgroup_storage_size
            ));
            let x = upload(m * k, 71);
            let pair = [upload(k * n, 37), upload(n, 19)];
            let alloc = |bytes, usage| {
                dev.create_buffer(&w::BufferDescriptor {
                    label: None,
                    size: (m * n * bytes) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let out = alloc(2, U::STORAGE | U::COPY_SRC | U::COPY_DST);
            let stage = alloc(2, U::COPY_DST | U::MAP_READ);
            let mut run = |pipelined: bool| -> Result<Vec<f32>> {
                let mut b = Builder {
                    subgroup: false,
                    tile: matmul::Tile::M16K16,
                    dev,
                    pipelines: &mut pipelines,
                    ops: vec![],
                    captures: vec![],
                    trace: false,
                };
                if pipelined {
                    b.linear(&x, &pair, &out, (m, k, n), true, n == 2048)?;
                } else {
                    let tile = if n == 512 {
                        matmul::Tile::M8K32
                    } else {
                        matmul::Tile::M16K16
                    };
                    b.dispatch(
                        tile.shader(k, n, true, n == 2048),
                        &[&x, &pair[0], &pair[1], &out],
                        tile.grid(m, n),
                    )?;
                }
                let mut cmd = dev.create_command_encoder(&Default::default());
                cmd.clear_buffer(&out, 0, None);
                encode(&mut cmd, &b.ops);
                cmd.copy_buffer_to_buffer(&out, 0, &stage, 0, stage.size());
                gpu.setup.queue.submit([cmd.finish()]);
                read(dev, &stage, stage.size(), true)
            };
            let expected = run(false)?;
            for (i, (a, b)) in expected.iter().zip(run(true)?).enumerate() {
                assert_eq!(*a, b, "K={k}, N={n}, index={i}");
            }
            if k == 2048 {
                // A nonzero FP32 residual exposes both a missing add and a
                // missing FP16 round-trip in the fused contraction.
                let initial: Vec<f32> = (0..m * n).map(|i| (i % 53) as f32 / 17.0 - 1.0).collect();
                let dst = alloc(4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
                let stage = alloc(4, U::MAP_READ | U::COPY_DST);
                gpu.setup
                    .queue
                    .write_buffer(&dst, 0, bytemuck::cast_slice(&initial));
                let mut b = Builder {
                    subgroup: false,
                    tile: matmul::Tile::M16K16,
                    dev,
                    pipelines: &mut pipelines,
                    ops: vec![],
                    captures: vec![],
                    trace: false,
                };
                b.dispatch(down_residual(), &[&x, &pair[0], &pair[1], &dst], grid(m, n))?;
                let mut cmd = dev.create_command_encoder(&Default::default());
                encode(&mut cmd, &b.ops);
                cmd.copy_buffer_to_buffer(&dst, 0, &stage, 0, stage.size());
                gpu.setup.queue.submit([cmd.finish()]);
                let actual = read(dev, &stage, stage.size(), false)?;
                for (i, value) in actual.iter().enumerate() {
                    assert_eq!(*value, initial[i] + expected[i], "fused residual at {i}");
                }
            }
        }
        Ok(())
    }
}
