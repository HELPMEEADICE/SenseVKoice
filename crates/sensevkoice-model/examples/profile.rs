//! Fence each operation in the real graph and report wall clock timings.
use anyhow::{Result, bail, ensure};
use sensevkoice_core::{Device, Features, Language, Precision};
use sensevkoice_model::Model;
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 5,
        "profile MODEL_DIR CMVN.f32 GPU_INDEX fp32|fp16"
    );
    let precision = match args[4].as_str() {
        "fp32" => Precision::Fp32,
        "fp16" => Precision::Fp16,
        _ => bail!("unknown precision"),
    };
    let gpu = sensevkoice_backend::open(&Device::Vulkan(args[3].parse()?), precision)?;
    let device = gpu.device;
    let fused = std::env::var_os("SVK_BURN_ONLY").is_none();
    let model = if fused {
        if std::env::var_os("SVK_PROFILE_INT8").is_some() {
            Model::load_intel_int8(Path::new(&args[1]), &device, &gpu.setup)?
        } else {
            Model::load_wgpu(Path::new(&args[1]), &device, gpu.precision, &gpu.setup)?
        }
    } else {
        Model::load(Path::new(&args[1]), &device, gpu.precision)?
    };
    let raw = fs::read(&args[2])?;
    ensure!(raw.len().is_multiple_of(560 * 4), "invalid CMVN");
    let f = Features {
        frames: raw.len() / (560 * 4),
        data: raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
    };
    eprintln!("{} {:?} T={}", gpu.name, gpu.precision, f.frames + 4);
    let expected = model.predict(&f, Language::Auto, true)?;
    let mut times = BTreeMap::new();
    let mut totals = vec![];
    for i in 0..4 {
        device.sync()?;
        let start = Instant::now();
        let mut prev = start;
        let ids = model.predict_marked(&f, Language::Auto, true, &mut |name| {
            device.sync()?;
            let dt = prev.elapsed().as_secs_f64() * 1000.;
            if i > 0 {
                times.entry(name).or_insert_with(Vec::new).push(dt);
            }
            prev = Instant::now();
            Ok(())
        })?;
        if i > 0 {
            totals.push(start.elapsed().as_secs_f64() * 1000.);
        }
        ensure!(ids == expected, "profile changed frame IDs");
    }
    if fused {
        for _ in 0..3 {
            match model.profile_encoder() {
                Ok(times) => eprintln!("GPU timestamp totals ms {times:?}"),
                Err(err) => {
                    eprintln!("GPU timestamps unavailable: {err:#}");
                    break;
                }
            }
        }
    }
    eprintln!("synchronized totals ms {totals:?}");
    println!("operation,count_per_pass,mean_total_ms,p50_call_ms,p95_call_ms");
    for (name, mut values) in times {
        values.sort_by(f64::total_cmp);
        let n = values.len();
        println!(
            "{name},{},{:.6},{:.6},{:.6}",
            n / 3,
            values.iter().sum::<f64>() / 3.,
            values[n / 2],
            values[(n * 95).div_ceil(100) - 1]
        );
    }
    Ok(())
}
