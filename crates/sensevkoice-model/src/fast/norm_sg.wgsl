// One eight-lane group reduces a 512-element row in the original tree order.
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<V>;

// Fold offsets 64, 32, 16 and 8 locally, then exchange across the eight lanes.
fn reduce(a:vec4f,b0:vec4f,c:vec4f,d:vec4f)->f32 {
    let v=(a+c)+(b0+d);
    let pair=v.xy+v.zw;
    var total=pair.x+pair.y;
    total+=subgroupShuffleXor(total,4u);
    total+=subgroupShuffleXor(total,2u);
    total+=subgroupShuffleXor(total,1u);
    return total;
}

@compute @workgroup_size(8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(subgroup_invocation_id) lane:u32){
    let i=g.x*128u+lane;
    let one=vec4f(1.0);
    let a0=x[i+0u];
    let a1=x[i+8u];
    let a2=x[i+16u];
    let a3=x[i+24u];
    let a4=x[i+32u];
    let a5=x[i+40u];
    let a6=x[i+48u];
    let a7=x[i+56u];
    let a8=x[i+64u];
    let a9=x[i+72u];
    let a10=x[i+80u];
    let a11=x[i+88u];
    let a12=x[i+96u];
    let a13=x[i+104u];
    let a14=x[i+112u];
    let a15=x[i+120u];
    let as0=vec4f(dot(a0,one),dot(a1,one),dot(a2,one),dot(a3,one));
    let as1=vec4f(dot(a4,one),dot(a5,one),dot(a6,one),dot(a7,one));
    let as2=vec4f(dot(a8,one),dot(a9,one),dot(a10,one),dot(a11,one));
    let as3=vec4f(dot(a12,one),dot(a13,one),dot(a14,one),dot(a15,one));
    let mean=vec4f(reduce(as0,as1,as2,as3)/512.0);
    let v0=a0-mean;
    let v1=a1-mean;
    let v2=a2-mean;
    let v3=a3-mean;
    let v4=a4-mean;
    let v5=a5-mean;
    let v6=a6-mean;
    let v7=a7-mean;
    let v8=a8-mean;
    let v9=a9-mean;
    let v10=a10-mean;
    let v11=a11-mean;
    let v12=a12-mean;
    let v13=a13-mean;
    let v14=a14-mean;
    let v15=a15-mean;
    let vs0=vec4f(dot(v0,v0),dot(v1,v1),dot(v2,v2),dot(v3,v3));
    let vs1=vec4f(dot(v4,v4),dot(v5,v5),dot(v6,v6),dot(v7,v7));
    let vs2=vec4f(dot(v8,v8),dot(v9,v9),dot(v10,v10),dot(v11,v11));
    let vs3=vec4f(dot(v12,v12),dot(v13,v13),dot(v14,v14),dot(v15,v15));
    let inv=inverseSqrt(reduce(vs0,vs1,vs2,vs3)/512.0+1e-5);
    y[i+0u]=V(v0*inv*w[lane+0u]+b[lane+0u]);
    y[i+8u]=V(v1*inv*w[lane+8u]+b[lane+8u]);
    y[i+16u]=V(v2*inv*w[lane+16u]+b[lane+16u]);
    y[i+24u]=V(v3*inv*w[lane+24u]+b[lane+24u]);
    y[i+32u]=V(v4*inv*w[lane+32u]+b[lane+32u]);
    y[i+40u]=V(v5*inv*w[lane+40u]+b[lane+40u]);
    y[i+48u]=V(v6*inv*w[lane+48u]+b[lane+48u]);
    y[i+56u]=V(v7*inv*w[lane+56u]+b[lane+56u]);
    y[i+64u]=V(v8*inv*w[lane+64u]+b[lane+64u]);
    y[i+72u]=V(v9*inv*w[lane+72u]+b[lane+72u]);
    y[i+80u]=V(v10*inv*w[lane+80u]+b[lane+80u]);
    y[i+88u]=V(v11*inv*w[lane+88u]+b[lane+88u]);
    y[i+96u]=V(v12*inv*w[lane+96u]+b[lane+96u]);
    y[i+104u]=V(v13*inv*w[lane+104u]+b[lane+104u]);
    y[i+112u]=V(v14*inv*w[lane+112u]+b[lane+112u]);
    y[i+120u]=V(v15*inv*w[lane+120u]+b[lane+120u]);
}
