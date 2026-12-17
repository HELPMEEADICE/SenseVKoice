use super::{Recognizer, audio::RATE};
use anyhow::{Result, ensure};
use serde::Serialize;

const FRAME: usize = RATE / 50;
const PAUSE: usize = RATE * 600 / 1000;
const PRE_ROLL: usize = RATE / 5;

/// A full replacement for the previous hypothesis with this segment ID.
#[derive(Debug, Serialize, PartialEq)]
pub struct StreamEvent {
    pub segment: u64,
    pub is_final: bool,
    pub text: String,
}

/// Synchronous 16 kHz mono recognition. Each stream owns its pending audio.
pub struct Stream<'a> {
    recognizer: &'a Recognizer,
    state: State,
}

impl Recognizer {
    /// Update every 20..60000 ms of audio (rounded up to 20 ms frames).
    /// Zero disables partial results. Segments end after 600 ms of quiet
    /// or at the configured segment limit, capped at 10 seconds.
    pub fn stream(&self, interval_ms: usize) -> Result<Stream<'_>> {
        ensure!(
            interval_ms == 0 || (20..=60000).contains(&interval_ms),
            "invalid stream interval"
        );
        Ok(Stream {
            recognizer: self,
            state: State {
                limit: self.config.segment_seconds.min(10) * RATE,
                interval: interval_ms.div_ceil(20) * FRAME,
                ..State::default()
            },
        })
    }
}

impl Stream<'_> {
    /// Push arbitrary chunks of normalized mono f32 PCM. Discard the stream on error.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<StreamEvent>> {
        ensure!(pcm.iter().all(|v| v.abs() < 1e10), "invalid PCM");
        self.state.feed(pcm, false, |samples| {
            Ok(self.recognizer.transcribe_pcm(samples, RATE as u32)?.text)
        })
    }

    /// Commit any remaining speech, including an incomplete frame.
    pub fn finish(mut self) -> Result<Vec<StreamEvent>> {
        self.state.feed(&[], true, |samples| {
            Ok(self.recognizer.transcribe_pcm(samples, RATE as u32)?.text)
        })
    }
}

#[derive(Default)]
struct State {
    pcm: Vec<f32>,
    limit: usize,
    interval: usize,
    segment: u64,
    onset: usize,
    quiet: usize,
    last: Option<(usize, String)>,
}

impl State {
    fn feed(
        &mut self,
        mut input: &[f32],
        eof: bool,
        mut decode: impl FnMut(&[f32]) -> Result<String>,
    ) -> Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        while !input.is_empty() || (eof && !self.pcm.is_empty()) {
            let take = input.len().min(FRAME - self.pcm.len() % FRAME);
            self.pcm.extend_from_slice(&input[..take]);
            input = &input[take..];
            let n = self.pcm.len();
            let remainder = n % FRAME;
            if remainder != 0 && !eof {
                break;
            }
            if !eof || remainder != 0 {
                let len = if remainder == 0 { FRAME } else { remainder };
                let frame = &self.pcm[n - len..];
                // Ignore isolated clicks. Once triggered, keep speech active through short gaps.
                let loud = frame.iter().map(|x| x * x).sum::<f32>() > 1e-5 * len as f32;
                if loud {
                    self.onset = (self.onset + len).min(3 * FRAME);
                    self.quiet = 0;
                } else if self.onset < 3 * FRAME {
                    self.onset = 0;
                } else {
                    self.quiet += len;
                }
            }
            if self.onset < 3 * FRAME {
                if eof {
                    break;
                }
                if n > PRE_ROLL {
                    self.pcm.drain(..n - PRE_ROLL);
                }
                continue;
            }
            let is_final = eof || n >= self.limit || self.quiet >= PAUSE;
            if !is_final && (self.interval == 0 || !n.is_multiple_of(self.interval)) {
                continue;
            }
            let text = match self.last.take() {
                Some((len, text)) if len == n => text,
                _ => decode(&self.pcm)?,
            };
            if !is_final {
                self.last = Some((n, text.clone()));
            }
            events.push(StreamEvent {
                segment: self.segment,
                is_final,
                text,
            });
            if is_final {
                self.pcm.clear();
                self.onset = 0;
                self.quiet = 0;
                self.segment += 1;
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &[f32], chunk: usize, interval: usize) -> Vec<StreamEvent> {
        let mut state = State {
            limit: RATE,
            interval,
            ..State::default()
        };
        let decode = |pcm: &[f32]| Ok(pcm.len().to_string());
        let mut events = Vec::new();
        for block in input.chunks(chunk) {
            events.extend(state.feed(block, false, decode).unwrap());
            assert!(state.pcm.len() < RATE);
        }
        events.extend(state.feed(&[], true, decode).unwrap());
        events
    }

    #[test]
    fn pause_limit_and_incomplete_tail_are_chunk_independent() {
        let mut pcm = vec![0.2; FRAME * 10];
        pcm.extend(vec![0.; PAUSE]);
        pcm.extend(vec![0.2; RATE + FRAME * 5 + 7]);
        let events = run(&pcm, 113, RATE / 2);
        assert_eq!(events, run(&pcm, pcm.len(), RATE / 2));
        assert_eq!(
            events
                .iter()
                .map(|e| (e.segment, e.is_final, e.text.as_str()))
                .collect::<Vec<_>>(),
            [
                (0, false, "8000"),
                (0, true, "12800"),
                (1, false, "8000"),
                (1, true, "16000"),
                (2, true, "1607")
            ]
        );
        assert_eq!(
            run(&pcm, 1, 0),
            events
                .into_iter()
                .filter(|e| e.is_final)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn quiet_and_clicks_do_not_trigger() {
        let mut pcm = vec![0.; RATE * 3];
        pcm[FRAME..3 * FRAME].fill(0.1);
        assert!(run(&pcm, 317, FRAME).is_empty());
        assert!(run(&[], 1, FRAME).is_empty());
    }

    #[test]
    fn final_reuses_last_partial_at_exact_boundary() {
        let mut state = State {
            limit: RATE,
            interval: FRAME * 4,
            ..State::default()
        };
        let events = state
            .feed(&[0.1; FRAME * 4], false, |_| Ok("test".into()))
            .unwrap();
        assert!(!events[0].is_final);
        let last = state.feed(&[], true, |_| panic!()).unwrap();
        assert!(last[0].is_final);
        assert_eq!(last[0].text, events[0].text);
    }
}
