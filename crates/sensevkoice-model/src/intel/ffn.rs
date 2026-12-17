//! Row-major FP16 projection for Intel subgroups with at least eight lanes.
//! One subgroup broadcasts eight A rows without shared buffers or barriers.
//! Bind A at its exact size. N and K must be multiples of 64 and 16 respectively.
pub fn grid(m: usize, n: usize) -> (u32, u32, u32) {
    (n.div_ceil(64) as u32, m.div_ceil(8) as u32, 1)
}
/// The expansion projection uses two interleaved sums to reduce rounding
/// drift before ReLU. Bias and the final merge are always evaluated in FP32.
pub fn shader(k: usize, n: usize, relu: bool) -> String {
    debug_assert!(k.is_multiple_of(16) && n.is_multiple_of(64));
    // K and offset count pairs of vec4h. h counts individual vectors to keep
    // weight indexing and both accumulation orders unchanged.
    let sums = if relu { 2 } else { 1 };
    let mut s = format!(
        r#"
enable f16;
alias V = vec4h;
struct Pair {{ first: V, second: V }}
const K = {}u;
const N = {}u;
@group(0) @binding(0) var<storage,read> a:array<Pair>;
@group(0) @binding(1) var<storage,read> b:array<V>;
@group(0) @binding(2) var<storage,read> bias:array<V>;
@group(0) @binding(3) var<storage,read_write> c:array<V>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(subgroup_invocation_id) sg:u32){{
    let i=id.y*8u;
    let j=id.x;
    let m=arrayLength(&a)/K;
    let offset=min(i+sg%8u,m-1u)*K;
"#,
        k / 8,
        n / 4
    );
    for r in 0..8 {
        for grp in 0..sums {
            s += &format!("    var acc{grp}_{r}=V(0.0h);\n");
        }
    }
    s += "    for(var h=0u;h<2u*K;h+=4u){\n";
    for u in 0..4 {
        let pair = u / 2;
        if u % 2 == 0 {
            s += &format!("        let packed{pair}=a[offset+h/2u+{pair}u];\n");
        }
        let field = if u % 2 == 0 { "first" } else { "second" };
        s += &format!("        {{\n        let value=packed{pair}.{field};\n");
        for r in 0..8 {
            s += &format!("        let a{r}=subgroupBroadcast(value,{r}u);\n");
        }
        for (p, lane) in ["x", "y", "z", "w"].iter().enumerate() {
            let grp = u % sums;
            let t = u * 4 + p;
            s += &format!("        let b{p}=b[(4u*h+{t}u)*N+j];\n");
            for r in 0..8 {
                s += &format!("        acc{grp}_{r}=fma(V(a{r}.{lane}),b{p},acc{grp}_{r});\n");
            }
        }
        s += "        }\n";
    }
    s += "    }\n    let beta=vec4f(bias[j]);\n";
    for r in 0..8 {
        let mut val = format!("vec4f(acc0_{r})");
        for grp in 1..sums {
            val += &format!("+vec4f(acc{grp}_{r})");
        }
        val += "+beta";
        let val = if relu {
            format!("max({val},vec4f(0.0))")
        } else {
            val
        };
        s += &format!("    if(i+{r}u<m){{ c[(i+{r}u)*N+j]=V({val}); }}\n");
    }
    s += "}\n";
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_input_strides() {
        for k in [560, 512, 2048] {
            let source = shader(k, 512, false);
            assert!(source.contains(&format!("const K = {}u;", k / 8)));
            assert_eq!(source.matches("=a[offset+").count(), 2);
            let fields: Vec<_> = source
                .lines()
                .filter_map(|line| line.trim().strip_prefix("let value="))
                .collect();
            assert_eq!(
                fields,
                [
                    "packed0.first;",
                    "packed0.second;",
                    "packed1.first;",
                    "packed1.second;"
                ]
            );
        }
    }

    #[test]
    fn subgroup_tiles_and_accumulation() {
        assert_eq!(grid(87, 2048), (32, 11, 1));
        assert_eq!(grid(171, 512), (8, 22, 1));
        assert!(shader(512, 2048, true).contains("vec4f(acc1_7)"));
        assert!(!shader(2048, 512, false).contains("acc1_7"));
    }
}
