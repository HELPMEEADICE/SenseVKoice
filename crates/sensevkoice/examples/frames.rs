//! Compare uncollapsed frame IDs across builds. GPUs default to FP16 here.
//! Use --fp32 to match the default CLI, or --trace-dir DIR to dump one
//! utterance's named tensors as little-endian f32 files in a new directory.
//! Use DEVICE=cpu and RAYON_NUM_THREADS to control the CPU worker count.
//! Set SVK_FRAME_PROFILE to also print five GPU timestamp samples per input.
//! With --replay WAV, respond to each stdin line with one predict time in ms.
use anyhow::{Result, ensure};
use sensevkoice_audio::{Frontend, read_wav};
use sensevkoice_core::{Device, Language, Precision};
use sensevkoice_model::Model;
use std::{
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() >= 4,
        "frames MODEL_DIR DEVICE [--fp32] [--replay | --trace-dir DIR] WAV..."
    );
    let fp32 = args[3] == "--fp32";
    let files = &args[3 + usize::from(fp32)..];
    let (files, replay, trace) = match files {
        [arg, wav] if arg == "--replay" => (std::slice::from_ref(wav), true, None),
        [arg, dir, wav] if arg == "--trace-dir" => {
            (std::slice::from_ref(wav), false, Some(Path::new(dir)))
        }
        [first, ..] if first != "--replay" && first != "--trace-dir" => (files, false, None),
        _ => anyhow::bail!("expected WAV files, --replay WAV or --trace-dir DIR WAV"),
    };
    let dir = Path::new(&args[1]);
    let frontend = Frontend::load(dir)?;
    let cpu = args[2].eq_ignore_ascii_case("cpu");
    let model = if cpu {
        Model::load_cpu(dir)?
    } else {
        let precision = if fp32 {
            Precision::Fp32
        } else {
            Precision::Fp16
        };
        let gpu = sensevkoice_backend::open(&Device::Named(args[2].clone()), precision)?;
        ensure!(
            gpu.precision == precision,
            "requested precision unavailable"
        );
        Model::load_vulkan(dir, gpu, false)?
    };
    for file in files {
        let features = frontend.extract(&read_wav(Path::new(file))?)?;
        let ids = model.predict(&features, Language::Auto, true)?;
        println!("{file} {ids:?}");
        if let Some(path) = trace {
            std::fs::create_dir(path)?;
            model.trace(&features, Language::Auto, true, |name, data| {
                let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(path.join(format!("{name}.f32")), bytes)?;
                Ok(())
            })?;
        } else if replay {
            io::stdout().flush()?;
            for line in io::stdin().lock().lines() {
                line?;
                let start = Instant::now();
                let actual = model.predict(&features, Language::Auto, true)?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                ensure!(actual == ids, "unstable frame IDs in {file}");
                println!("{ms}");
                io::stdout().flush()?;
            }
        } else if !cpu && std::env::var_os("SVK_FRAME_PROFILE").is_some() {
            for _ in 0..5 {
                eprintln!("{:?}", model.profile_encoder()?);
            }
        }
    }
    Ok(())
}
