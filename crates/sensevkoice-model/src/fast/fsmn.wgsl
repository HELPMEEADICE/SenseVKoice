// Value projection plus centered 11-tap depthwise memory and residual.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read> taps:array<V>;
@group(0) @binding(2) var<storage,read> context:array<V>;
@group(0) @binding(3) var<storage,read_write> x:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> memory:array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
    let row=id.x/128u;
    let c=id.x%128u;
    let t=arrayLength(&qkv)/384u;
    var acc=vec4f(qkv[row*384u+256u+c]);
    for(var j=0u;j<11u;j++){
        let r=row+j-5u;
        if(r<t){
            acc=fma(vec4f(qkv[r*384u+256u+c]),vec4f(taps[j*128u+c]),acc);
        }
    }
    memory[id.x]=acc;
    x[id.x]+=vec4f(context[id.x])+acc;
}
