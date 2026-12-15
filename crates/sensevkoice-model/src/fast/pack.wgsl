// Convert row-major FP16 weights once, on the selected device.
// Each invocation scans four output channels. One byte per K, low byte first.
enable f16;
@group(0) @binding(0) var<storage,read> source:array<vec4h>;
@group(0) @binding(1) var<storage,read_write> output_words:array<vec4u>;
@group(0) @binding(2) var<storage,read_write> scales:array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let j=id.x;
    let n=arrayLength(&scales);
    if(j>=n){return;}
    let k=arrayLength(&source)/n;
    var peak=vec4f(1e-12);
    for(var i=0u;i<k;i++){
        peak=max(peak,abs(vec4f(source[i*n+j])));
    }
    let scale=peak/127.;
    scales[j]=scale;
    for(var i=0u;i<k;i+=4u){
        var words=vec4u(0);
        for(var p=0u;p<4u;p++){
            let v=vec4f(source[(i+p)*n+j])/scale;
            let bytes=bitcast<vec4u>(vec4i(round(clamp(v,vec4f(-127.),vec4f(127.)))));
            words|=(bytes&vec4u(255u))<<vec4u(p*8u);
        }
        // Contiguous [64-column panel, K/4, 16] vec4 words except for CTC.
        let idx=select(i/4u*n+j,j/16u*(k*4u)+i*4u+j%16u,n%16u==0u);
        output_words[idx]=words;
    }
}
