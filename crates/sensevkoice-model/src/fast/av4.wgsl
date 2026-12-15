// Reuse each 4-channel value across four queries in the same head.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read> scores:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<V>;
@compute @workgroup_size(32,1)
fn main(@builtin(global_invocation_id) id:vec3u){
    let t=arrayLength(&qkv)/384u;
    let row=id.y*4u;
    let base=(id.x/32u*t+row)*t;
    let dst=row*128u+id.x;
    var a=vec4f(0.);
    var b=vec4f(0.);
    var c=vec4f(0.);
    var d=vec4f(0.);
    let b1=base+select(0u,t,row+1u<t);
    let b2=base+select(0u,2u*t,row+2u<t);
    let b3=base+select(0u,3u*t,row+3u<t);
    for(var i=0u;i<t;i++){
        let v=vec4f(qkv[i*384u+256u+id.x]);
        a=fma(v,vec4f(scores[base+i]),a);
        b=fma(v,vec4f(scores[b1+i]),b);
        c=fma(v,vec4f(scores[b2+i]),c);
        d=fma(v,vec4f(scores[b3+i]),d);
    }
    y[dst]=V(a);
    if(row+1u<t){y[dst+128u]=V(b);}
    if(row+2u<t){y[dst+256u]=V(c);}
    if(row+3u<t){y[dst+384u]=V(d);}
}
