// Keep Q and K in FP16 through shared memory, then widen before FMA.
// A padding vector shifts successive rows across shared memory banks.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
var<workgroup> queries:array<V,264>;
var<workgroup> keys:array<V,264>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) l:vec3u,
        @builtin(local_invocation_index) idx:u32){
    let t=arrayLength(&qkv)/384u;
    let head=g.z*32u;
    let channel=idx%32u;
    for(var row=idx/32u;row<8u;row+=2u){
        let slot=row*33u+channel;
        let q=min(g.y*8u+row,t-1u);
        let k=min(g.x*8u+row,t-1u);
        queries[slot]=qkv[q*384u+head+channel];
        keys[slot]=qkv[k*384u+128u+head+channel];
    }
    workgroupBarrier();
    let x=g.x*8u+l.x;
    let y=g.y*8u+l.y;
    if(x>=t||y>=t){return;}
    var a=vec4f(0.0);
    let query=l.y*33u;
    let key=l.x*33u;
    for(var i=0u;i<32u;i+=8u){
        let q0=vec4f(queries[query+i+0u]);
        let k0=vec4f(keys[key+i+0u]);
        let q1=vec4f(queries[query+i+1u]);
        let k1=vec4f(keys[key+i+1u]);
        let q2=vec4f(queries[query+i+2u]);
        let k2=vec4f(keys[key+i+2u]);
        let q3=vec4f(queries[query+i+3u]);
        let k3=vec4f(keys[key+i+3u]);
        let q4=vec4f(queries[query+i+4u]);
        let k4=vec4f(keys[key+i+4u]);
        let q5=vec4f(queries[query+i+5u]);
        let k5=vec4f(keys[key+i+5u]);
        let q6=vec4f(queries[query+i+6u]);
        let k6=vec4f(keys[key+i+6u]);
        let q7=vec4f(queries[query+i+7u]);
        let k7=vec4f(keys[key+i+7u]);
        a=fma(q0,k0,a);
        a=fma(q1,k1,a);
        a=fma(q2,k2,a);
        a=fma(q3,k3,a);
        a=fma(q4,k4,a);
        a=fma(q5,k5,a);
        a=fma(q6,k6,a);
        a=fma(q7,k7,a);
    }
    scores[(g.z*t+y)*t+x]=dot(a,vec4f(0.088388347648));
}
