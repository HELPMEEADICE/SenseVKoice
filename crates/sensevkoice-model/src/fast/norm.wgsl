// Each workgroup normalizes one row, including the initial 560-wide row.
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<V>;
var<workgroup> sums:array<f32,128>;
fn reduce(value:f32, lane:u32)->f32 {
    sums[lane]=value;
    workgroupBarrier();
    for (var s=64u;s>0u;s>>=1u) {
        if(lane<s){ sums[lane]+=sums[lane+s]; }
        workgroupBarrier();
    }
    let result=sums[0];
    workgroupBarrier();
    return result;
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let width=arrayLength(&w);
    let base=g.x*width;
    var sum=0.0;
    for(var i=lane;i<width;i+=128u){sum+=dot(x[base+i],vec4f(1.0));}
    let mean=reduce(sum,lane)/f32(width*4u);
    var ss=0.0;
    for(var i=lane;i<width;i+=128u){
        let d=x[base+i]-vec4f(mean);
        ss+=dot(d,d);
    }
    let inv=inverseSqrt(reduce(ss,lane)/f32(width*4u)+1e-5);
    for(var i=lane;i<width;i+=128u){
        y[base+i]=V((x[base+i]-vec4f(mean))*inv*w[i]+b[i]);
    }
}
