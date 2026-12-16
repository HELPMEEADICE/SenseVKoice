//! Vulkan row-major projections with fused bias and optional ReLU.
//! A 16 × 4 workgroup stages 256 elements of A per K step. NVIDIA uses
//! 8 × 32 for narrow FP16 projections and 16 × 16 otherwise. Intel uses 32 × 8.
//! All tiles reuse 64 output columns and accumulate in FP32.
//! Bind A at exact length and pad N to a multiple of 4.
#[derive(Clone, Copy)]
pub enum Tile {
    M32K8,
    M16K16,
    M8K32,
}
impl Tile {
    fn rows(self) -> usize {
        match self {
            Self::M32K8 => 8,
            Self::M16K16 => 4,
            Self::M8K32 => 2,
        }
    }
    pub fn grid(self, m: usize, n: usize) -> (u32, u32, u32) {
        (n.div_ceil(64) as u32, m.div_ceil(4 * self.rows()) as u32, 1)
    }
    pub fn shader(self, k: usize, n: usize, fp16: bool, relu: bool) -> String {
        let rows = self.rows();
        let tile = rows * 4;
        let step = 16 / rows;
        debug_assert_eq!(k % (4 * step), 0);
        let vectors = step * 64;
        let mut s = format!(
            r#"
{enable}
alias V = vec4<{storage}>;
const K4 = {k4}u;
const N4 = {n4}u;
@group(0) @binding(0) var<storage, read> a: array<V>;
@group(0) @binding(1) var<storage, read> b: array<V>;
@group(0) @binding(2) var<storage, read> bias: array<V>;
@group(0) @binding(3) var<storage, read_write> c: array<V>;

var<workgroup> lhs: array<vec4f, 64>;
var<workgroup> rhs: array<vec4f, {vectors}>;

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) id: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
        @builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_index) lane: u32) {{
    let i = id.y * {rows}u;
    let j = id.x;
    let m = arrayLength(&a) / K4;
"#,
            enable = if fp16 { "enable f16;" } else { "" },
            storage = if fp16 { "f16" } else { "f32" },
            k4 = k / 4,
            n4 = n / 4
        );
        for r in 0..rows {
            s += &format!("    var acc{r} = vec4f(0.0);\n");
        }
        // Edge invocations must reach both barriers. Replicate the last valid
        // row/column for their loads, and predicate only the final stores.
        s += &format!(
            r#"
    for (var h = 0u; h < K4; h += {step}u) {{
        workgroupBarrier();
        lhs[lane] = vec4f(a[min(wid.y * {tile}u + lane / {step}u, m - 1u) * K4 + h + lane % {step}u]);
"#
        );
        for block in 0..step {
            let dst = block * 64;
            let src = block * 4;
            s += &format!(
                "        rhs[lane + {dst}u] = vec4f(b[(4u * h + lid.y + {src}u) * N4 + min(j, N4 - 1u)]);\n"
            );
        }
        s += "        workgroupBarrier();\n";
        // Unroll the K tile in source so neither accumulator nor shared-memory
        // addressing requires dynamically indexed private arrays on the GPU.
        for chunk in 0..step {
            s += "        {\n";
            for r in 0..rows {
                let off = step * r + chunk;
                s += &format!("            let a{r} = vec4f(lhs[lid.y * 16u + {off}u]);\n");
            }
            for (p, component) in ["x", "y", "z", "w"].iter().enumerate() {
                let off = (chunk * 4 + p) * 16;
                s += &format!("            let b{p} = vec4f(rhs[lid.x + {off}u]);\n");
                for r in 0..rows {
                    s += &format!(
                        "            acc{r} = fma(vec4f(a{r}.{component}), b{p}, acc{r});\n"
                    );
                }
            }
            s += "        }\n";
        }
        s += r#"
    }
    if (j >= N4) { return; }
    let beta = vec4f(bias[j]);
"#;
        for r in 0..rows {
            let value = if relu {
                format!("max(acc{r} + beta, vec4f(0.0))")
            } else {
                format!("acc{r} + beta")
            };
            s += &format!("    if (i + {r}u < m) {{ c[(i + {r}u) * N4 + j] = V({value}); }}\n");
        }
        s += "}\n";
        s
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_partial_tiles() {
        assert_eq!(Tile::M8K32.grid(87, 512), (8, 11, 1));
        assert_eq!(Tile::M8K32.grid(171, 512), (8, 22, 1));
        assert_eq!(Tile::M16K16.grid(87, 2048), (32, 6, 1));
        assert_eq!(Tile::M32K8.grid(32, 64), (1, 1, 1));
        assert_eq!(Tile::M32K8.grid(87, 2048), (32, 3, 1));
        assert_eq!(Tile::M32K8.grid(171, 25056), (392, 6, 1));
    }
}
