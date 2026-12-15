use sensevkoice::{Device, Language, Precision, Recognizer, RecognizerConfig};
fn main() -> anyhow::Result<()> {
    let config = RecognizerConfig::builder()
        .model_dir("models/sensevoice-small")
        .device(Device::Vulkan(0))
        .precision(Precision::Fp16)
        .language(Language::Auto)
        .cpu_fallback(true)
        .build()?;
    let engine = Recognizer::new(config)?;
    let result = engine.transcribe_file("models/sensevoice-small/zh.wav")?;
    println!("{:?}", result);
    Ok(())
}
