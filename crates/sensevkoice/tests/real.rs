use sensevkoice::*;
use std::{path::Path, sync::atomic::AtomicBool};

#[test]
#[ignore = "requires converted weights and upstream zh.wav"]
fn official_clip() -> anyhow::Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/sensevoice-small");
    let r = Recognizer::new(
        RecognizerConfig::builder()
            .model_dir(&dir)
            .device(Device::Vulkan(usize::MAX))
            .cpu_fallback(true),
    )?;
    assert!(
        r.transcribe_cancellable(&[0.; 400], 16000, &AtomicBool::new(true))
            .is_err()
    );
    let t = r.transcribe_file(dir.join("zh.wav"))?;
    assert_eq!(t.backend, "cpu");
    assert!(t.fallback_reason.is_some());
    assert_eq!(t.text, "开放时间早上9点至下午5点。");
    assert_eq!(t.language.as_deref(), Some("zh"));
    assert_eq!(t.emotion.as_deref(), Some("NEUTRAL"));
    assert_eq!(t.events, ["Speech"]);
    assert_eq!(t.tokens, r.transcribe_file(dir.join("zh.wav"))?.tokens);
    Ok(())
}

#[test]
#[ignore = "requires converted weights, upstream zh.wav and a Vulkan GPU"]
fn vulkan_plan_reuse() -> anyhow::Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/sensevoice-small");
    let adapters = list_devices()?;
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let r = Recognizer::new(
            RecognizerConfig::builder()
                .model_dir(&dir)
                .device(Device::Vulkan(adapter.index))
                .precision(Precision::Fp16)
                .cpu_fallback(false),
        )?;
        let first = r.transcribe_file(dir.join("zh.wav"))?;
        assert_eq!(first.backend, "vulkan");
        assert_eq!(first.encoder, "spirv");
        if matches!(adapter.vendor_id, 0x8086 | 0x10de) {
            assert!(first.resident);
        }
        if adapter.vendor_id != 0x8086 {
            assert!(!first.subgroup_fp16);
        }
        assert_eq!(first.text, "开放时间早上9点至下午5点。");
        for samples in [400, 16000, 16000] {
            r.transcribe_pcm(&vec![0.0; samples], 16000)?;
        }
        assert_eq!(first.tokens, r.transcribe_file(dir.join("zh.wav"))?.tokens);
    }
    Ok(())
}
#[test]
#[ignore = "requires Intel Vulkan FP16 subgroups, converted weights and zh.wav"]
fn intel_mixed_projection_parity() -> anyhow::Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/sensevoice-small");
    let config = RecognizerConfig::builder()
        .model_dir(&dir)
        .device(Device::Named("Intel".into()))
        .precision(Precision::Fp16)
        .cpu_fallback(false);
    let reference = Recognizer::new(config.clone())?.transcribe_file(dir.join("zh.wav"))?;
    assert!(!reference.int8_projections);
    let r = Recognizer::new(config.intel_int8(true))?;
    for n in [400, 16000] {
        let t = r.transcribe_pcm(&vec![0.; n], 16000)?;
        assert!(t.int8_projections && t.resident && t.subgroup_fp16);
        let result = r.transcribe_file(dir.join("zh.wav"))?;
        assert_eq!(result.tokens, reference.tokens);
        assert_eq!(result.backend, "vulkan");
    }
    Ok(())
}
