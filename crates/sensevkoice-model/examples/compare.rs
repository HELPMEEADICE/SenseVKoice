//! Compare every observed tensor to tools/reference/export.py.
use anyhow::{Result, ensure};
use sensevkoice_core::{Device, Features, Language, Precision};
use sensevkoice_model::Model;
use std::{fs, path::Path};

fn read(path: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(path)?;
    ensure!(raw.len() % 4 == 0, "truncated FP32 tensor");
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

fn ids(data: &[f32], vocab: usize) -> Vec<usize> {
    data.chunks_exact(vocab)
        .map(|row| (1..row.len()).fold(0, |prev, i| if row[i] > row[prev] { i } else { prev }))
        .collect()
}

fn collapse(mut frame: Vec<usize>) -> Vec<usize> {
    frame.dedup();
    frame.retain(|&id| id != 0);
    frame
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        (4..=6).contains(&args.len()),
        "compare MODEL_DIR CMVN.f32 REFERENCE_DIR [GPU_INDEX] [fp16]"
    );
    let (model, precision) = if let Some(index) = args.get(4) {
        let p = if args.get(5).is_some_and(|a| a == "fp16") {
            Precision::Fp16
        } else {
            Precision::Fp32
        };
        let gpu = sensevkoice_backend::open(&Device::Vulkan(index.parse()?), p)?;
        eprintln!("{} {:?}", gpu.name, gpu.precision);
        let precision = gpu.precision;
        (
            Model::load_vulkan(
                Path::new(&args[1]),
                gpu,
                std::env::var_os("SVK_PROFILE_INT8").is_some(),
            )?,
            precision,
        )
    } else {
        (Model::load_cpu(Path::new(&args[1]))?, Precision::Fp32)
    };
    let data = read(Path::new(&args[2]))?;
    let x = Features {
        frames: data.len() / 560,
        data,
    };
    let threshold = match precision {
        Precision::Fp32 => 0.9999,
        Precision::Fp16 => 0.99,
    };
    let mut observed = std::collections::BTreeSet::new();
    let mut expected = Vec::new();
    let mut failed = Vec::new();
    println!("name,max_abs,mean_abs,relative_l1,cosine");
    model.trace(&x, Language::Auto, true, |name, t| {
        ensure!(observed.insert(name.to_owned()), "duplicate {name}");
        let actual = t;
        let reference = read(&Path::new(&args[3]).join(format!("{name}.f32")))?;
        ensure!(actual.len() == reference.len(), "shape mismatch for {name}");
        let (mut max, mut sum, mut norm, mut dot, mut aa, mut bb) = (0f64, 0., 0., 0., 0., 0.);
        for (&a, &b) in actual.iter().zip(&reference) {
            let (a, b) = (a as f64, b as f64);
            ensure!(a.is_finite() && b.is_finite(), "invalid tensor {name}");
            let err = (a - b).abs();
            max = max.max(err);
            sum += err;
            norm += b.abs();
            dot += a * b;
            aa += a * a;
            bb += b * b;
        }
        let cos = dot / (aa * bb).sqrt();
        println!(
            "{name},{max:.9},{:.9},{:.9},{cos:.10}",
            sum / (actual.len() as f64),
            sum / norm.max(1e-12)
        );
        if !cos.is_finite() || cos < threshold {
            failed.push(name.to_string())
        }
        if name == "logits" {
            let vocab = t.len() / (x.frames + 4);
            expected = ids(&reference, vocab);
            let found = ids(actual, vocab);
            let matches = expected.iter().zip(&found).filter(|(a, b)| a == b).count();
            eprintln!("trace frame agreement {matches}/{}", expected.len());
            ensure!(
                collapse(expected.clone()) == collapse(found),
                "trace CTC token mismatch"
            );
        }
        Ok(())
    })?;
    for key in ["embedding", "tp_norm", "logits"] {
        ensure!(observed.contains(key), "missing {key}");
    }
    for i in 0..70 {
        for prefix in ["attention", "fsmn", "layer"] {
            ensure!(
                observed.contains(&format!("{prefix}{i}")),
                "missing {prefix}{i}"
            );
        }
    }
    let prediction = model.predict(&x, Language::Auto, true)?;
    let matches = expected
        .iter()
        .zip(&prediction)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!("predict frame agreement {matches}/{}", expected.len());
    ensure!(
        collapse(expected) == collapse(prediction),
        "predict CTC token mismatch"
    );
    ensure!(failed.is_empty(), "cosine below {threshold}: {failed:?}");
    Ok(())
}
