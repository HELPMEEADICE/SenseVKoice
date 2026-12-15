// One winner per 256 classes. Resolve ties in favor of the first class.
// The host rejects a negative id if any contributing logit was non-finite.
@group(0) @binding(0) var<storage,read> logits:array<V>;
@group(0) @binding(1) var<storage,read_write> result:array<vec2f>;
var<workgroup> candidates:array<vec2f,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let index=group.x*64u+lane;
    var best=vec2f(bitcast<f32>(0xff7fffffu),25055.0);
    if(index<6264u){
        let v=vec4f(logits[group.y*6264u+index]);
        for(var i=0u;i<4u;i++){
            let token=index*4u+i;
            if(token<25055u){
                if((bitcast<u32>(v[i])&0x7f800000u)==0x7f800000u){best=vec2f(0.0,-1.0);break;}
                if(v[i]>best.x || best.y==25055.0){best=vec2f(v[i],f32(token));}
            }
        }
    }
    candidates[lane]=best;
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){
            let a=candidates[lane]; let b=candidates[lane+stride];
            if(b.y<0.0 || (a.y>=0.0 && (b.x>a.x || (b.x==a.x && b.y<a.y)))){candidates[lane]=b;}
        }
        workgroupBarrier();
    }
    if(lane==0u){result[group.y*98u+group.x]=candidates[0];}
}
