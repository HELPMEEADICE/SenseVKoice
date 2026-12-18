//! Emit uncollapsed frame IDs for cross-build Vulkan FP16 comparisons.
//! Set SVK_FRAME_PROFILE to also print five GPU timestamp samples per input.
use anyhow::{Result, ensure};
use sensevkoice_audio::{Frontend, read_wav};
use sensevkoice_core::{Device, Language, Precision};
use sensevkoice_model::Model;
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() >= 4, "frames MODEL_DIR DEVICE WAV...");
    let dir = Path::new(&args[1]);
    let frontend = Frontend::load(dir)?;
    let gpu = sensevkoice_backend::open(&Device::Named(args[2].clone()), Precision::Fp16)?;
    ensure!(gpu.precision == Precision::Fp16, "FP16 required");
    let model = Model::load_vulkan(dir, gpu, false)?;
    for file in &args[3..] {
        let features = frontend.extract(&read_wav(Path::new(file))?)?;
        let ids = model.predict(&features, Language::Auto, true)?;
        println!("{file} {ids:?}");
        if std::env::var_os("SVK_FRAME_PROFILE").is_some() {
            for _ in 0..5 {
                eprintln!("{:?}", model.profile_encoder()?);
            }
        }
    }
    Ok(())
}
