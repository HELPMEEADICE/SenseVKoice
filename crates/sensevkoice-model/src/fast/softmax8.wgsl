// A single partial subgroup performs both reductions without scratch memory.
@group(0) @binding(0) var<storage,read_write> scores:array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(num_workgroups) groups:vec3u){
    let t=groups.x/4u;
    let base=g.x*t;
    var peak=-3.402823e38;
    for(var i=lane;i<t;i+=8u){peak=max(peak,scores[base+i]);}
    peak=subgroupMax(peak);
    var total=0.0;
    for(var i=lane;i<t;i+=8u){
        let e=exp(scores[base+i]-peak);
        scores[base+i]=e;
        total+=e;
    }
    let den=subgroupAdd(total);
    for(var i=lane;i<t;i+=8u){scores[base+i]/=den;}
}
