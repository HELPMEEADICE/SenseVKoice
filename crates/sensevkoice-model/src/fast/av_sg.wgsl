// Broadcast one attention probability per query across value channels.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read> scores:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<V>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(subgroup_invocation_id) lane:u32){
    let t=arrayLength(&qkv)/384u;
    let row=id.y*8u;
    let base=(id.x/32u*t+min(row+lane%8u,t-1u))*t;
    let dst=row*128u+id.x;
    var a0=vec4f(0.);
    var a1=vec4f(0.);
    var a2=vec4f(0.);
    var a3=vec4f(0.);
    var a4=vec4f(0.);
    var a5=vec4f(0.);
    var a6=vec4f(0.);
    var a7=vec4f(0.);
    for(var i=0u;i<t;i++){
        let v=vec4f(qkv[i*384u+256u+id.x]);
        let p=scores[base+i];
        a0=fma(v,vec4f(subgroupBroadcast(p,0u)),a0);
        a1=fma(v,vec4f(subgroupBroadcast(p,1u)),a1);
        a2=fma(v,vec4f(subgroupBroadcast(p,2u)),a2);
        a3=fma(v,vec4f(subgroupBroadcast(p,3u)),a3);
        a4=fma(v,vec4f(subgroupBroadcast(p,4u)),a4);
        a5=fma(v,vec4f(subgroupBroadcast(p,5u)),a5);
        a6=fma(v,vec4f(subgroupBroadcast(p,6u)),a6);
        a7=fma(v,vec4f(subgroupBroadcast(p,7u)),a7);
    }
    if(row+0u<t){y[dst+0u*128u]=V(a0);}
    if(row+1u<t){y[dst+1u*128u]=V(a1);}
    if(row+2u<t){y[dst+2u*128u]=V(a2);}
    if(row+3u<t){y[dst+3u*128u]=V(a3);}
    if(row+4u<t){y[dst+4u*128u]=V(a4);}
    if(row+5u<t){y[dst+5u*128u]=V(a5);}
    if(row+6u<t){y[dst+6u*128u]=V(a6);}
    if(row+7u<t){y[dst+7u*128u]=V(a7);}
}
