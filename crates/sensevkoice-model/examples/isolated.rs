//! Measure individual FP16 projections including one queue wait per call.
//! This isolates dispatch shapes, not their contribution to a resident graph.
use anyhow::Result;
use sensevkoice_backend::open;
use sensevkoice_core::{Device, Precision};
use sensevkoice_model::vulkan_gemm;

fn main() -> Result<()> {
    println!("gpu,t,k,n,median_us");
    for adapter in sensevkoice_backend::list_devices()? {
        let i = adapter.index;
        let gpu = open(&Device::Vulkan(i), Precision::Fp16)?;
        if gpu.precision != Precision::Fp16 {
            eprintln!("Skipping {} without FP16", gpu.name);
            continue;
        }
        for t in [87, 104, 170] {
            for (k, n) in [(512, 1536), (512, 2048), (2048, 512), (512, 512)] {
                let mut times = vulkan_gemm(gpu.clone(), t, k, n, 111)?;
                let samples = &mut times[10..];
                samples.sort_by(f64::total_cmp);
                println!("{i},{t},{k},{n},{:.2}", samples[50] * 1000.);
            }
        }
    }
    Ok(())
}
