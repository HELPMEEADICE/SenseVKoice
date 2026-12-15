//! Intel subgroup projection. Activations are [M,K/4] and weights [K/4,N],
//! both packed low byte first. Group B into 64-column panels for full tiles.
//! A non-aligned width (padded CTC) keeps the original row-major stride. K and N are multiples of 8 and 4 respectively.
//! Each subgroup must have at least eight active lanes.
fn tile_rows(n: usize) -> usize {
    if n == 512 { 4 } else { 8 }
}

pub fn grid(m: usize, n: usize) -> (u32, u32, u32) {
    (n.div_ceil(64) as u32, m.div_ceil(tile_rows(n)) as u32, 1)
}

pub fn shader(k: usize, n: usize, relu: bool) -> String {
    debug_assert!(k.is_multiple_of(8) && n.is_multiple_of(4));
    let tile = tile_rows(n);
    // Unroll whole groups of packed words. Initial QKV has K=560, not a
    // multiple of 32, so choose a step dividing K/4 without padding.
    let step = if tile == 8 && k.is_multiple_of(32) {
        8
    } else if k.is_multiple_of(16) {
        4
    } else {
        2
    };
    let mut s = format!(
        r#"
enable f16;
const K4={}u;
const N4={}u;
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<vec4u>;
@group(0) @binding(2) var<storage,read> bias:array<vec4h>;
@group(0) @binding(3) var<storage,read_write> c:array<vec4h>;
@group(0) @binding(4) var<storage,read> rows:array<f32>;
@group(0) @binding(5) var<storage,read> cols:array<vec4f>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(subgroup_invocation_id) sg:u32){{
    let i=id.y*{tile}u;
    let j=min(id.x,N4-1u);
    let m=arrayLength(&a)/K4;
    let offset=min(i+sg%{tile}u,m-1u)*K4;
"#,
        k / 4,
        n / 4
    );
    for r in 0..tile {
        s += &format!("    var acc{r}=vec4i(0);\n");
    }
    s += &format!("    for(var h=0u;h<K4;h+={step}u){{\n");
    for u in 0..step {
        s += &format!(
            "        {{\n        let value=a[offset+h+{u}u];\n        let w=b[select((h+{u}u)*N4+j,j/16u*(K4*16u)+(h+{u}u)*16u+j%16u,N4%16u==0u)];\n"
        );
        for r in 0..tile {
            s += &format!("        let x{r}=subgroupBroadcast(value,{r}u);\n");
            s += &format!(
                "        acc{r}+=vec4i(dot4I8Packed(x{r},w.x),dot4I8Packed(x{r},w.y),dot4I8Packed(x{r},w.z),dot4I8Packed(x{r},w.w));\n"
            );
        }
        s += "        }\n";
    }
    s += "    }\n    if(id.x>=N4){return;}\n    let beta=vec4f(bias[j]);\n    let scale=cols[j];\n";
    for r in 0..tile {
        let val = format!("vec4f(acc{r})*rows[i+{r}u]*scale+beta");
        let val = if relu {
            format!("max({val},vec4f(0.0))")
        } else {
            val
        };
        s += &format!("    if(i+{r}u<m){{ c[(i+{r}u)*N4+j]=vec4h({val}); }}\n");
    }
    s += "}\n";
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_shapes() {
        assert_eq!(grid(87, 25056), (392, 11, 1));
        assert_eq!(grid(87, 2048), (32, 11, 1));
        assert_eq!(grid(87, 512), (8, 22, 1));
        for (k, n, step) in [(560, 1536, 4), (512, 2048, 8), (2048, 512, 4)] {
            let code = shader(k, n, n == 2048);
            assert!(code.contains(&format!("h+={step}u")));
            assert_eq!(
                code.matches("dot4I8Packed").count(),
                4 * step * tile_rows(n)
            );
        }
    }
}
