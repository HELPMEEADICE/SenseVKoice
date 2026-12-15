@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read> scores:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<V>;
@compute @workgroup_size(32,4)
fn main(@builtin(global_invocation_id) id:vec3u){
    let t=arrayLength(&qkv)/384u;
    if(id.y>=t){return;}
    let base=(id.x/32u*t+id.y)*t;
    var acc=vec4f(0.0);
    for(var i=0u;i<t;i++){
        acc=fma(vec4f(qkv[i*384u+256u+id.x]),vec4f(scores[base+i]),acc);
    }
    y[id.y*128u+id.x]=V(acc);
}
