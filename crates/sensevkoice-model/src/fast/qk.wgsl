@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    let t=arrayLength(&qkv)/384u;
    let x=id.x*2u;
    let y=id.y*2u;
    if(x>=t||y>=t){return;}
    let qi=y*384u+id.z*32u;
    let ki=x*384u+128u+id.z*32u;
    let qj=qi+select(0u,384u,y+1u<t);
    let kj=ki+select(0u,384u,x+1u<t);
    var a=vec4f(0.0);
    var b=vec4f(0.0);
    var c=vec4f(0.0);
    var d=vec4f(0.0);
    for(var i=0u;i<32u;i++){
        let q0=vec4f(qkv[qi+i]);
        let k0=vec4f(qkv[ki+i]);
        let q1=vec4f(qkv[qj+i]);
        let k1=vec4f(qkv[kj+i]);
        a=fma(q0,k0,a);
        b=fma(q0,k1,b);
        c=fma(q1,k0,c);
        d=fma(q1,k1,d);
    }
    let p=(id.z*t+y)*t+x;
    let s=vec4f(0.088388347648);
    scores[p]=dot(a,s);
    if(x+1u<t){scores[p+1u]=dot(b,s);}
    if(y+1u<t){
        scores[p+t]=dot(c,s);
        if(x+1u<t){scores[p+t+1u]=dot(d,s);}
    }
}
