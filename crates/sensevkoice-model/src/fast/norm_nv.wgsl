// A single NVIDIA warp reduces a 512-element row in the original tree order.
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<V>;

fn reduce(v:vec4f)->f32 {
    let pair=v.xy+v.zw;
    var total=pair.x+pair.y;
    total+=subgroupShuffleXor(total,16u);
    total+=subgroupShuffleXor(total,8u);
    total+=subgroupShuffleXor(total,4u);
    total+=subgroupShuffleXor(total,2u);
    total+=subgroupShuffleXor(total,1u);
    return total;
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(subgroup_invocation_id) lane:u32){
    let i=g.x*128u+lane;
    let a=x[i];
    let c=x[i+32u];
    let d=x[i+64u];
    let e=x[i+96u];
    let one=vec4f(1.0);
    let mean=vec4f(reduce(vec4f(dot(a,one),dot(c,one),dot(d,one),dot(e,one)))/512.0);
    let v0=a-mean;
    let v1=c-mean;
    let v2=d-mean;
    let v3=e-mean;
    let ss=reduce(vec4f(dot(v0,v0),dot(v1,v1),dot(v2,v2),dot(v3,v3)));
    let inv=inverseSqrt(ss/512.0+1e-5);
    y[i]=V(v0*inv*w[lane]+b[lane]);
    y[i+32u]=V(v1*inv*w[lane+32u]+b[lane+32u]);
    y[i+64u]=V(v2*inv*w[lane+64u]+b[lane+64u]);
    y[i+96u]=V(v3*inv*w[lane+96u]+b[lane+96u]);
}
