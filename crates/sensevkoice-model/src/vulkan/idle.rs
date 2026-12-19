//! Optional, time-limited Intel GPU activity between interactive requests.
use super::State;
use std::{
    sync::{
        Arc, Mutex,
        mpsc::{self, RecvTimeoutError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_millis(10);

fn parse_window(text: &str) -> Option<Duration> {
    let ms = text.parse::<u64>().ok()?;
    (11..=1000).contains(&ms).then(|| Duration::from_millis(ms))
}

pub(super) fn window() -> Option<Duration> {
    parse_window(&std::env::var("SVK_INTEL_KEEP_ALIVE_MS").ok()?)
}

pub(super) struct KeepAlive {
    tx: Option<mpsc::SyncSender<Instant>>,
    worker: Option<JoinHandle<()>>,
}

impl KeepAlive {
    pub(super) fn start(state: Arc<Mutex<State>>, window: Duration) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Instant>(1);
        let worker = thread::Builder::new()
            .name("svk-intel-idle".into())
            .spawn(move || {
                while let Ok(mut last) = rx.recv() {
                    let mut tick = last;
                    loop {
                        let wait = PERIOD.saturating_sub(tick.elapsed());
                        match rx.recv_timeout(wait) {
                            Ok(next) => {
                                last = next;
                                tick = next;
                            }
                            Err(RecvTimeoutError::Disconnected) => return,
                            Err(RecvTimeoutError::Timeout) => {
                                // Never queue behind a real model invocation. Its
                                // next successful prediction starts a fresh window.
                                let Ok(guard) = state.try_lock() else { break };
                                if last.elapsed() >= window {
                                    break;
                                }
                                tick = Instant::now();
                                if guard.rt.keep_alive().is_err() {
                                    return;
                                }
                            }
                        }
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub(super) fn arm(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(Instant::now());
        }
    }
}

impl Drop for KeepAlive {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_bounded_windows_enable_activity() {
        for input in ["", "0", "10", "1001", "-1", "true", "300ms"] {
            assert_eq!(parse_window(input), None);
        }
        assert_eq!(parse_window("350"), Some(Duration::from_millis(350)));
        assert_eq!(parse_window("1000"), Some(Duration::from_secs(1)));
    }
}
