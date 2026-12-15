@group(0) @binding(0) var<storage,read> delta:array<V>;
@group(0) @binding(1) var<storage,read_write> x:array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
    x[id.x]+=vec4f(delta[id.x]);
}
