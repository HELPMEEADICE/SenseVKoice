// Symmetric dynamic activation quantization, one subgroup per frame.
// K is baked into the shader. The output binding has exactly M*K bytes.
@group(0) @binding(0) var<storage,read> x:array<vec4h>;
@group(0) @binding(1) var<storage,read_write> packed:array<u32>;
@group(0) @binding(2) var<storage,read_write> scales:array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let base=g.x*K4;
    var peak=vec4f(0.0);
    var bad=false;
    for(var j=lane;j<K4;j+=8u){
        let v=abs(vec4f(x[base+j]));
        bad=bad || any(bitcast<vec4u>(v)>=vec4u(0x7f800000u));
        peak=max(peak,v);
    }
    let a=subgroupMax(max(max(peak.x,peak.y),max(peak.z,peak.w)));
    let invalid=subgroupAny(bad);
    let scale=max(a,1e-12)/127.0;
    if(lane==0u){ scales[g.x]=select(scale,bitcast<f32>(0x7fc00000u),invalid); }
    for(var j=lane;j<K4;j+=8u){
        let z=round(vec4f(x[base+j])/scale);
        packed[base+j]=pack4xI8(vec4i(clamp(z,vec4f(-127.),vec4f(127.))));
    }
}
