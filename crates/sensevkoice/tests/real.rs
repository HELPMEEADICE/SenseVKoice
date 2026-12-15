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
