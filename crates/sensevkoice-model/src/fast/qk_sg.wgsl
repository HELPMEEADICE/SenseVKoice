// Eight queries share one key. Preserve FP32 reduction order across all 128 channels.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(subgroup_invocation_id) lane:u32){
    let t=arrayLength(&qkv)/384u;
    let x=id.x;
    let y=id.y*8u;
    let qi=min(y+lane%8u,t-1u)*384u+id.z*32u;
    let ki=min(x,t-1u)*384u+128u+id.z*32u;
    var a0=vec4f(0.0);
    var a1=vec4f(0.0);
    var a2=vec4f(0.0);
    var a3=vec4f(0.0);
    var a4=vec4f(0.0);
    var a5=vec4f(0.0);
    var a6=vec4f(0.0);
    var a7=vec4f(0.0);
    for(var i=0u;i<32u;i++){
        let q=qkv[qi+i];
        let k=vec4f(qkv[ki+i]);
        a0=fma(vec4f(subgroupBroadcast(q,0u)),k,a0);
        a1=fma(vec4f(subgroupBroadcast(q,1u)),k,a1);
        a2=fma(vec4f(subgroupBroadcast(q,2u)),k,a2);
        a3=fma(vec4f(subgroupBroadcast(q,3u)),k,a3);
        a4=fma(vec4f(subgroupBroadcast(q,4u)),k,a4);
        a5=fma(vec4f(subgroupBroadcast(q,5u)),k,a5);
        a6=fma(vec4f(subgroupBroadcast(q,6u)),k,a6);
        a7=fma(vec4f(subgroupBroadcast(q,7u)),k,a7);
    }
    let p=(id.z*t+y)*t+x;
    let scale=vec4f(0.088388347648);
    if(x<t && y+0u<t){scores[p+0u*t]=dot(a0,scale);}
    if(x<t && y+1u<t){scores[p+1u*t]=dot(a1,scale);}
    if(x<t && y+2u<t){scores[p+2u*t]=dot(a2,scale);}
    if(x<t && y+3u<t){scores[p+3u*t]=dot(a3,scale);}
    if(x<t && y+4u<t){scores[p+4u*t]=dot(a4,scale);}
    if(x<t && y+5u<t){scores[p+5u*t]=dot(a5,scale);}
    if(x<t && y+6u<t){scores[p+6u*t]=dot(a6,scale);}
    if(x<t && y+7u<t){scores[p+7u*t]=dot(a7,scale);}
}
