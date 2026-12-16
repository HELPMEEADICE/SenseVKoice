// Cooperatively stage 16 queries and 16 keys. Each warp fetches a
// contiguous head. XOR the channel with the row to spread shared reads.
@group(0) @binding(0) var<storage,read> qkv:array<V>;
@group(0) @binding(1) var<storage,read_write> scores:array<f32>;
var<workgroup> queries:array<vec4f,512>;
var<workgroup> keys:array<vec4f,512>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) l:vec3u,
        @builtin(local_invocation_index) idx:u32){
    let t=arrayLength(&qkv)/384u;
    let head=g.z*32u;
    let channel=idx%32u;
    for(var row=idx/32u;row<16u;row+=2u){
        let slot=row*32u+(channel^row);
        let q=min(g.y*16u+row,t-1u);
        let k=min(g.x*16u+row,t-1u);
        queries[slot]=vec4f(qkv[q*384u+head+channel]);
        keys[slot]=vec4f(qkv[k*384u+128u+head+channel]);
    }
    workgroupBarrier();
    let x=g.x*16u+l.x;
    let y=g.y*16u+l.y;
    if(x>=t||y>=t){return;}
    var a=vec4f(0.0);
    var b=vec4f(0.0);
    var c=vec4f(0.0);
    var d=vec4f(0.0);
    for(var i=0u;i<32u;i++){
        let q0=queries[l.y*32u+(i^l.y)];
        let q1=queries[(l.y+8u)*32u+(i^(l.y+8u))];
        let k0=keys[l.x*32u+(i^l.x)];
        let k1=keys[(l.x+8u)*32u+(i^(l.x+8u))];
        a=fma(q0,k0,a);
        b=fma(q0,k1,b);
        c=fma(q1,k0,c);
        d=fma(q1,k1,d);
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
