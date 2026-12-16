// One warp per (head, query). Keep the softmax row local through AV.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read> scores:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<V>;
var<workgroup> weights:array<f32,CAPACITY>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_invocation_id) lane:u32,
        @builtin(num_workgroups) groups:vec3u){
    let t=groups.y;
    let base=(g.x*t+g.y)*t;
    var peak=-3.402823e38;
    for(var i=lane;i<t;i+=32u){peak=max(peak,scores[base+i]);}
    peak=subgroupMax(peak);
    // Four sums per lane reproduce the 128-thread softmax reduction tree.
    var sums=vec4f(0.);
    for(var i=lane;i<t;i+=32u){
        let e=exp(scores[base+i]-peak);
        weights[i]=e;
        sums[(i/32u)%4u]+=e;
    }
    let pair=sums.xy+sums.zw;
    var den=pair.x+pair.y;
    den+=subgroupShuffleXor(den,16u);
    den+=subgroupShuffleXor(den,8u);
    den+=subgroupShuffleXor(den,4u);
    den+=subgroupShuffleXor(den,2u);
    den+=subgroupShuffleXor(den,1u);
    for(var i=lane;i<t;i+=32u){weights[i]/=den;}
    workgroupBarrier();
    let channel=g.x*32u+lane;
    var acc=vec4f(0.);
    for(var i=0u;i<t;i++){
        acc=fma(vec4f(qkv[i*384u+256u+channel]),vec4f(weights[i]),acc);
    }
    y[g.y*128u+channel]=V(acc);
}
