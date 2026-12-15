@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
// Each 16x16 tile loads its Q and K rows once with contiguous reads.
var<workgroup> q:array<vec4f,512>;
var<workgroup> k:array<vec4f,512>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(local_invocation_id) l:vec3u){
    let t=arrayLength(&qkv)/384u;
    for(var r=lane/32u;r<16u;r+=2u){
        let c=lane%32u;
        let pos=g.z*32u+c;
        q[c*16u+r]=vec4f(qkv[min(g.y*16u+r,t-1u)*384u+pos]);
        k[c*16u+r]=vec4f(qkv[min(g.x*16u+r,t-1u)*384u+128u+pos]);
    }
    workgroupBarrier();
    let x=g.x*16u+l.x;
    let y=g.y*16u+l.y;
    let qi=l.y;
    let ki=l.x;
    var a=vec4f(0.0);
    var b=vec4f(0.0);
    var c=vec4f(0.0);
    var d=vec4f(0.0);
    for(var i=0u;i<32u;i++){
        let q0=vec4f(q[qi+i*16u]);
        let k0=vec4f(k[ki+i*16u]);
        let q1=vec4f(q[qi+8u+i*16u]);
        let k1=vec4f(k[ki+8u+i*16u]);
        a=fma(q0,k0,a);
        b=fma(q0,k1,b);
        c=fma(q1,k0,c);
        d=fma(q1,k1,d);
    }
    let p=(g.z*t+y)*t+x;
    let s=vec4f(0.088388347648);
    if(x<t && y<t){scores[p]=dot(a,s);}
    if(x+8u<t && y<t){scores[p+8u]=dot(b,s);}
    if(x<t && y+8u<t){scores[p+8u*t]=dot(c,s);}
    if(x+8u<t && y+8u<t){scores[p+8u*t+8u]=dot(d,s);}
}
