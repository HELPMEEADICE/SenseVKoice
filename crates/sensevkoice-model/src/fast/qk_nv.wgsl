// Keep Q and K in FP16 through shared memory, then widen before FMA.
// A padding vector shifts successive rows across shared memory banks.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
var<workgroup> queries:array<V,528>;
var<workgroup> keys:array<V,528>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) l:vec3u,
        @builtin(local_invocation_index) idx:u32){
    let t=arrayLength(&qkv)/384u;
    let head=g.z*32u;
    let channel=idx%32u;
    for(var row=idx/32u;row<16u;row+=2u){
        let slot=row*33u+channel;
        let q=min(g.y*16u+row,t-1u);
        let k=min(g.x*16u+row,t-1u);
        queries[slot]=qkv[q*384u+head+channel];
        keys[slot]=qkv[k*384u+128u+head+channel];
    }
    workgroupBarrier();
    let x=g.x*16u+l.x;
    let y=g.y*16u+l.y;
    if(x>=t||y>=t){return;}
    var a=vec4f(0.0);
    var b=vec4f(0.0);
    var c=vec4f(0.0);
    var d=vec4f(0.0);
    let query=l.y*33u;
    let key=l.x*33u;
    for(var i=0u;i<32u;i+=4u){
        {
            let q0=vec4f(queries[query+i+0u]);
            let q1=vec4f(queries[query+i+264u]);
            let k0=vec4f(keys[key+i+0u]);
            let k1=vec4f(keys[key+i+264u]);
            a=fma(q0,k0,a);
            b=fma(q0,k1,b);
            c=fma(q1,k0,c);
            d=fma(q1,k1,d);
        }
        {
            let q0=vec4f(queries[query+i+1u]);
            let q1=vec4f(queries[query+i+265u]);
            let k0=vec4f(keys[key+i+1u]);
            let k1=vec4f(keys[key+i+265u]);
            a=fma(q0,k0,a);
            b=fma(q0,k1,b);
            c=fma(q1,k0,c);
            d=fma(q1,k1,d);
        }
        {
            let q0=vec4f(queries[query+i+2u]);
            let q1=vec4f(queries[query+i+266u]);
            let k0=vec4f(keys[key+i+2u]);
            let k1=vec4f(keys[key+i+266u]);
            a=fma(q0,k0,a);
            b=fma(q0,k1,b);
            c=fma(q1,k0,c);
            d=fma(q1,k1,d);
        }
        {
            let q0=vec4f(queries[query+i+3u]);
            let q1=vec4f(queries[query+i+267u]);
            let k0=vec4f(keys[key+i+3u]);
            let k1=vec4f(keys[key+i+267u]);
            a=fma(q0,k0,a);
            b=fma(q0,k1,b);
            c=fma(q1,k0,c);
            d=fma(q1,k1,d);
        }
    }
    let p=(g.z*t+y)*t+x;
    let s=vec4f(0.088388347648);
    scores[p]=dot(a,s);
    if(x+8u<t){scores[p+8u]=dot(b,s);}
    if(y+8u<t){
        scores[p+8u*t]=dot(c,s);
        if(x+8u<t){scores[p+8u*t+8u]=dot(d,s);}
    }
}
