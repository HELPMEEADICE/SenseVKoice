// One workgroup per frame. A negative id poisons the entire frame, even if
// the remaining 97 groups have valid winners. Integer ids fit exactly in f32.
@group(0) @binding(0) var<storage,read> winners:array<vec2f>;
@group(0) @binding(1) var<storage,read_write> ids:array<f32>;
var<workgroup> candidates:array<vec2f,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    var best=vec2f(bitcast<f32>(0xff7fffffu),25055.0);
    if(lane<98u){ best=winners[group.x*98u+lane]; }
    candidates[lane]=best;
    workgroupBarrier();
    for(var stride=64u;stride>0u;stride>>=1u){
        if(lane<stride){
            let a=candidates[lane];
            let b=candidates[lane+stride];
            if(b.y<0.0 || (a.y>=0.0 && (b.x>a.x || (b.x==a.x && b.y<a.y)))){
                candidates[lane]=b;
            }
        }
        workgroupBarrier();
    }
    if(lane==0u){ids[group.x]=candidates[0].y;}
}
