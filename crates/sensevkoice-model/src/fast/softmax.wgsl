@group(0) @binding(0) var<storage,read_write> scores:array<f32>;
var<workgroup> tmp:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(num_workgroups) groups:vec3u){
    let t=groups.x/4u;
    let base=g.x*t;
    var peak=-3.402823e38;
    for(var i=lane;i<t;i+=128u){peak=max(peak,scores[base+i]);}
    tmp[lane]=peak;
    workgroupBarrier();
    for(var s=64u;s>0u;s>>=1u){
        if(lane<s){tmp[lane]=max(tmp[lane],tmp[lane+s]);}
        workgroupBarrier();
    }
    peak=tmp[0];
    workgroupBarrier();
    var total=0.0;
    for(var i=lane;i<t;i+=128u){
        let e=exp(scores[base+i]-peak);
        scores[base+i]=e;
        total+=e;
    }
    tmp[lane]=total;
    workgroupBarrier();
    for(var s=64u;s>0u;s>>=1u){
        if(lane<s){tmp[lane]+=tmp[lane+s];}
        workgroupBarrier();
    }
    for(var i=lane;i<t;i+=128u){scores[base+i]/=tmp[0];}
}
