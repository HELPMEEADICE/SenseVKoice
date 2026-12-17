//! Time a single encoder-sized GEMM including queue completion, excluding readback.
use anyhow::{Result, ensure};
use sensevkoice_backend::{list_devices, open};
use sensevkoice_core::{Device, Precision};
use sensevkoice_model::vulkan_gemm;
use serde_json::json;
use std::time::Instant;

fn main() -> Result<()> {
    let adapters = list_devices()?;
    ensure!(!adapters.is_empty(), "no Vulkan adapter");
    for a in adapters {
        for requested in [Precision::Fp32, Precision::Fp16] {
            let start = Instant::now();
            let gpu = open(&Device::Vulkan(a.index), requested)?;
            let init_ms = start.elapsed().as_secs_f64() * 1000.;
            let dtype = gpu.precision;
            let mut times = vulkan_gemm(gpu, 88, 512, 2048, 36)?;
            let first = times[0];
            // First use and five warmups share the measured recording.
            let samples = &mut times[6..];
            samples.sort_by(f64::total_cmp);

            println!(
                "{}",
                json!({
                    "adapter":a,"requested":format!("{requested:?}"),"actual":format!("{dtype:?}"),
                    "open_ms":init_ms,"first_ms":first,"mean_ms":samples.iter().sum::<f64>()/30.0,
                    "p50_ms":samples[14],"p95_ms":samples[28],"p99_ms":samples[29]
                })
            );
        }
    }
    Ok(())
}
