//! Time a single encoder-sized GEMM including queue completion, excluding readback.
use anyhow::{Result, ensure};
use burn::tensor::{FloatDType, Tensor};
use sensevkoice_backend::{list_devices, open};
use sensevkoice_core::{Device, Precision};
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
            let device = &gpu.device;
            let dtype = match gpu.precision {
                Precision::Fp32 => FloatDType::F32,
                Precision::Fp16 => FloatDType::F16,
            };
            let x = Tensor::<2>::ones([88, 512], device).cast(dtype);
            let w = Tensor::<2>::ones([512, 2048], device).cast(dtype);
            device.sync()?;
            let measure = || -> Result<f64> {
                let start = Instant::now();
                let y = x.clone().matmul(w.clone());
                device.sync()?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                ensure!(
                    y.dims() == [88, 2048] && y.dtype() == dtype.into(),
                    "unexpected matmul output"
                );
                let data = y.try_into_data_as::<f32>()?;
                ensure!(
                    data.as_slice::<f32>()?.iter().all(|v| *v == 512.),
                    "incorrect matmul"
                );
                Ok(ms)
            };
            let first = measure()?;
            for _ in 0..5 {
                measure()?;
            }
            let mut samples = (0..30).map(|_| measure()).collect::<Result<Vec<_>>>()?;
            samples.sort_by(f64::total_cmp);
            let memory = device.memory_pool_usage();
            println!(
                "{}",
                json!({
                    "adapter":a,"requested":format!("{requested:?}"),"actual":format!("{dtype:?}"),
                    "open_ms":init_ms,"first_ms":first,"mean_ms":samples.iter().sum::<f64>()/30.0,
                    "p50_ms":samples[14],"p95_ms":samples[28],"p99_ms":samples[29],
                    "pool_reserved_bytes":memory.as_ref().map(|m|m.bytes_reserved),
                    "pool_live_bytes":memory.as_ref().map(|m|m.bytes_in_use)
                })
            );
        }
    }
    Ok(())
}
