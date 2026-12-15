//! CTC greedy decoding and SenseVoice Small metadata.
use anyhow::{Context, Result, ensure};
use sensevkoice_core::{Decoded, Logits};
use std::path::Path;

pub struct Decoder {
    pieces: Vec<String>,
}

impl Decoder {
    /// Ordered SentencePiece vocabulary, one unescaped piece and numeric ID per line.
    pub fn load(dir: &Path) -> Result<Self> {
        let source =
            std::fs::read_to_string(dir.join("tokens.txt")).context("reading tokens.txt")?;
        let mut pieces = Vec::new();
        for (index, line) in source.lines().enumerate() {
            let (text, id) = line
                .rsplit_once(char::is_whitespace)
                .with_context(|| format!("malformed token {index}"))?;
            ensure!(
                !text.is_empty() && id.parse::<usize>()? == index,
                "bad vocabulary at index {index}"
            );
            pieces.push(text.to_owned());
        }
        ensure!(
            pieces.len() == 25055 && pieces[24884] == "<|zh|>" && pieces[25016] == "<|withitn|>",
            "expected SenseVoice Small tokens.txt"
        );
        Ok(Self { pieces })
    }

    /// Argmax ties are resolved to the first class, as in PyTorch.
    pub fn decode(&self, logits: &Logits) -> Result<Decoded> {
        ensure!(
            logits.vocab == self.pieces.len()
                && logits.frames.checked_mul(logits.vocab) == Some(logits.data.len()),
            "invalid CTC shape"
        );
        let mut ids = Vec::with_capacity(logits.frames);
        for row in logits.data.chunks_exact(logits.vocab) {
            let mut best = 0;
            for (i, &score) in row.iter().enumerate() {
                ensure!(score.is_finite(), "non-finite CTC score");
                if score > row[best] {
                    best = i
                }
            }
            ids.push(best);
        }
        self.decode_ids(&ids)
    }

    /// Accept frame-level argmax IDs. Collapse runs *before* removing blank 0.
    pub fn decode_ids(&self, frame_ids: &[usize]) -> Result<Decoded> {
        ensure!(!frame_ids.is_empty(), "no CTC frames");
        let mut out = empty();
        let mut last = 0;
        for &id in frame_ids {
            let repeated = id == last;
            last = id;
            if repeated || id == 0 {
                continue;
            }
            let piece = self.pieces.get(id).context("CTC id outside vocabulary")?;
            out.tokens.push(id);
            if let Some(tag) = piece.strip_prefix("<|").and_then(|s| s.strip_suffix("|>")) {
                match tag {
                    "HAPPY" | "SAD" | "ANGRY" | "NEUTRAL" | "FEARFUL" | "DISGUSTED"
                    | "SURPRISED" | "OTHER" => out.emotion = Some(tag.into()),
                    "Speech" | "BGM" | "Laughter" | "Applause" | "Cry" | "Sneeze" | "Breath"
                    | "Cough" | "Sing" | "Speech_Noise" | "GBG" | "nospeech" => {
                        if !out.events.iter().any(|s| s == tag) {
                            out.events.push(tag.into())
                        }
                    }
                    "EMO_UNKNOWN" | "Event_UNK" | "ASR" | "SER" | "AED" | "withitn" | "woitn" => {}
                    _ if tag.starts_with('/') || tag.starts_with("SPECIAL_TOKEN_") => {}
                    _ => out.language = Some(tag.into()),
                }
            } else if !matches!(piece.as_str(), "<s>" | "</s>") {
                out.text.push_str(piece);
            }
        }
        out.text = out.text.replace('▁', " ").trim().to_owned();
        Ok(out)
    }
}

fn empty() -> Decoded {
    Decoded {
        text: String::new(),
        language: None,
        emotion: None,
        events: vec![],
        tokens: vec![],
    }
}

/// Merge independently decoded segments. A conflicting label has no single value.
pub fn merge(parts: Vec<Decoded>) -> Decoded {
    let mut result = empty();
    if let Some(first) = parts.first() {
        result.language = first.language.clone();
        result.emotion = first.emotion.clone();
    }
    for part in parts {
        if part.language != result.language {
            result.language = None
        }
        if part.emotion != result.emotion {
            result.emotion = None
        }
        for event in part.events {
            if !result.events.contains(&event) {
                result.events.push(event)
            }
        }
        if !result.text.is_empty()
            && !part.text.is_empty()
            && (matches!(part.language.as_deref(), Some("en" | "ko"))
                || (result.text.ends_with(|c: char| c.is_ascii_alphanumeric())
                    && part.text.starts_with(|c: char| c.is_ascii_alphanumeric())))
        {
            result.text.push(' ');
        }
        result.text.push_str(&part.text);
        result.tokens.extend(part.tokens);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    fn decoder() -> Decoder {
        Decoder {
            pieces: [
                "<unk>",
                "▁hello",
                "s",
                "<|en|>",
                "<|Speech|>",
                "<|HAPPY|>",
                "<|woitn|>",
                "<|zh|>",
                "你好",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        }
    }
    #[test]
    fn greedy() -> Result<()> {
        let d = decoder();
        let ids = [3, 5, 4, 6, 1, 1, 2, 0, 2];
        let mut data = vec![0.; ids.len() * 9];
        for (i, &id) in ids.iter().enumerate() {
            data[i * 9 + id] = 1.;
        }
        let r = d.decode(&Logits {
            data,
            frames: ids.len(),
            vocab: 9,
        })?;
        assert_eq!(r.text, "helloss");
        assert_eq!(r.tokens, [3, 5, 4, 6, 1, 2, 2]);
        assert_eq!(r.language.as_deref(), Some("en"));
        assert_eq!(r.emotion.as_deref(), Some("HAPPY"));
        assert_eq!(r.events, ["Speech"]);
        assert!(d.decode_ids(&[9]).is_err());
        assert!(
            d.decode(&Logits {
                frames: 1,
                vocab: 9,
                data: vec![f32::NAN; 9]
            })
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn multilingual() -> Result<()> {
        let d = decoder();
        let r = merge(vec![
            d.decode_ids(&[3, 1])?,
            d.decode_ids(&[3, 1])?,
            d.decode_ids(&[7, 8])?,
        ]);
        assert_eq!(r.text, "hello hello你好");
        assert_eq!(r.language, None);
        Ok(())
    }
    #[test]
    #[ignore = "requires exported PyTorch logits and tests/audio/decode_reference.py"]
    fn reference_logits() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = Decoder::load(&root.join("models/sensevoice-small"))?;
        let raw = std::fs::read(root.join("scratch/reference/logits.f32"))?;
        let data: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let out = d.decode(&Logits {
            frames: data.len() / d.pieces.len(),
            vocab: d.pieces.len(),
            data,
        })?;
        let reference = std::fs::read_to_string(root.join("scratch/audio/transcript.txt"))?;
        println!("{out:?}");
        let tags = out
            .tokens
            .iter()
            .map(|id| &d.pieces[*id])
            .filter(|s| s.starts_with("<|"))
            .map(String::as_str)
            .collect::<String>();
        assert_eq!(format!("{tags}{}", out.text), reference);
        assert_eq!(out.language.as_deref(), Some("zh"));
        assert_eq!(out.emotion.as_deref(), Some("NEUTRAL"));
        assert_eq!(out.events, ["Speech"]);
        Ok(())
    }
    #[test]
    #[ignore = "requires converted official tokens.txt"]
    fn official_vocab() -> Result<()> {
        let d = Decoder::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/sensevoice-small"),
        )?;
        let r = d.decode_ids(&[24885, 25004, 24993, 25016, 3, 4])?;
        assert_eq!(r.text, "thes");
        assert_eq!(r.emotion.as_deref(), Some("NEUTRAL"));
        Ok(())
    }
}
