//! Compare uncollapsed frame IDs on Vulkan FP16 or CPU FP32 across builds.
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
    ensure!(args.len() >= 4, "frames MODEL_DIR DEVICE [--replay] WAV...");
    let replay = args[3] == "--replay";
    ensure!(!replay || args.len() == 5, "--replay requires one WAV");
    let dir = Path::new(&args[1]);
    let frontend = Frontend::load(dir)?;
    let cpu = args[2].eq_ignore_ascii_case("cpu");
    let model = if cpu {
        Model::load_cpu(dir)?
    } else {
        let gpu = sensevkoice_backend::open(&Device::Named(args[2].clone()), Precision::Fp16)?;
        ensure!(gpu.precision == Precision::Fp16, "FP16 required");
        Model::load_vulkan(dir, gpu, false)?
    };
    for file in &args[3 + usize::from(replay)..] {
        let features = frontend.extract(&read_wav(Path::new(file))?)?;
        let ids = model.predict(&features, Language::Auto, true)?;
        println!("{file} {ids:?}");
        if replay {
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
