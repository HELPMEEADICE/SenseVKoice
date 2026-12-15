//! C callers own each returned UTF-8 JSON string.
use sensevkoice::{Recognizer, RecognizerConfig};
use std::ffi::{CStr, CString, c_char};

/// # Safety
/// Both pointers must reference NUL-terminated strings valid until return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn svk_transcribe(dir: *const c_char, wav: *const c_char) -> *mut c_char {
    let result = std::panic::catch_unwind(|| -> anyhow::Result<String> {
        anyhow::ensure!(!dir.is_null() && !wav.is_null(), "null path");
        // SAFETY: Pointers are non-null and the caller guarantees the C strings' lifetimes.
        let (dir, wav) = unsafe { (CStr::from_ptr(dir), CStr::from_ptr(wav)) };
        let r = Recognizer::new(RecognizerConfig::builder().model_dir(dir.to_str()?))?;
        Ok(serde_json::to_string(&r.transcribe_file(wav.to_str()?)?)?)
    });
    let json = match result {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => serde_json::json!({"error":format!("{e:#}")}).to_string(),
        Err(_) => r#"{"error":"inference panic"}"#.into(),
    };
    CString::new(json)
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}
/// # Safety
/// Pass NULL or an unmodified result of svk_transcribe exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn svk_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: Ownership of the original CString is returned by the caller.
        drop(unsafe { CString::from_raw(ptr) })
    }
}
#[test]
fn null_input() {
    // SAFETY: Null paths are rejected, and the error buffer is freed once.
    unsafe {
        let p = svk_transcribe(std::ptr::null(), std::ptr::null());
        assert!(!p.is_null());
        assert!(CStr::from_ptr(p).to_bytes().starts_with(b"{\"error\""));
        svk_free(p);
    }
}
