use anyhow::{Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use sensevkoice::*;
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(
    name = "sensevkoice",
    version,
    about = "SenseVKoice offline SenseVoice Small ASR"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    #[arg(long, global = true)]
    json: bool,
    #[arg(long, global = true, default_value = "models/sensevoice-small")]
    model_dir: PathBuf,
}
#[derive(Subcommand)]
enum Command {
    Devices,
    Info,
    /// Read raw 16 kHz mono signed PCM16 LE from stdin until EOF.
    Stream {
        /// Partial update interval in audio milliseconds (0 for finals only).
        #[arg(long, default_value_t = 800)]
        interval_ms: usize,
        #[command(flatten)]
        options: Options,
    },
    Transcribe {
        input: PathBuf,
        #[command(flatten)]
        options: Options,
    },
    Benchmark {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        warmup: usize,
        #[arg(long, default_value_t = 30)]
        iterations: usize,
        #[arg(long)]
        all_devices: bool,
        #[command(flatten)]
        options: Options,
    },
}
#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Auto,
    Vulkan,
    Cpu,
}
#[derive(Args)]
struct Options {
    #[arg(long, value_enum, default_value = "auto")]
    backend: Backend,
    #[arg(long)]
    device: Option<String>,
    #[arg(long,default_value="fp32",value_parser=["fp16","fp32"])]
    precision: String,
    /// Enable mixed INT8 projections on Intel Vulkan with --precision fp16.
    #[arg(long)]
    intel_int8: bool,
    #[arg(long, default_value = "auto")]
    language: String,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    #[arg(long)]
    no_itn: bool,
    #[arg(long)]
    cpu_fallback: bool,
}
impl Options {
    fn config(&self, dir: PathBuf) -> Result<RecognizerConfig> {
        let language = match self.language.as_str() {
            "zh" => Language::Zh,
            "en" => Language::En,
            "ja" => Language::Ja,
            "ko" => Language::Ko,
            "yue" => Language::Yue,
            "auto" => Language::Auto,
            _ => bail!("expected auto, zh, en, ja, ko or yue"),
        };
        let device = match (&self.backend, &self.device) {
            (Backend::Cpu, None) => Device::Cpu,
            (Backend::Cpu, Some(_)) => bail!("--device requires Vulkan"),
            (_, Some(s)) => s
                .parse()
                .map(Device::Vulkan)
                .unwrap_or_else(|_| Device::Named(s.clone())),
            _ => Device::Auto,
        };
        RecognizerConfig::builder()
            .model_dir(dir)
            .language(language)
            .itn(!self.no_itn)
            .intel_int8(self.intel_int8)
            .threads(self.threads)
            .device(device)
            .precision(if self.precision == "fp16" {
                Precision::Fp16
            } else {
                Precision::Fp32
            })
            .cpu_fallback(
                self.cpu_fallback
                    || (matches!(self.backend, Backend::Auto) && self.device.is_none()),
            )
            .build()
    }
}
fn stats(series: &[f64]) -> Value {
    let mut times = series.to_vec();
    times.sort_by(f64::total_cmp);
    let q = |p: usize| times[(times.len() * p).div_ceil(100) - 1];
    json!({
        "mean_ms": times.iter().sum::<f64>()/times.len() as f64,
        "p50_ms": q(50),
        "p95_ms": q(95),
        "p99_ms": q(99),
        "max_ms": q(100),
        "p95_minus_p50_ms": q(95)-q(50)
    })
}
fn benchmark(c: RecognizerConfig, input: &PathBuf, warmup: usize, n: usize) -> Result<Value> {
    ensure!((1..=100000).contains(&n), "iterations must be 1..100000");
    let start = Instant::now();
    let threads = c.threads;
    let requested = c.precision;
    let r = Recognizer::new(c)?;
    let load = start.elapsed().as_secs_f64() * 1e3;
    let run = || r.transcribe_file(input);
    let first = run()?;
    let warmup_start = Instant::now();
    let mut warmup_changed = 0usize;
    for _ in 0..warmup {
        let x = run()?;
        ensure!(x.backend == first.backend, "backend changed during warmup");
        if x.tokens != first.tokens {
            warmup_changed += 1;
        }
    }
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1e3;
    let mut totals = Vec::with_capacity(n);
    let mut inference = Vec::with_capacity(n);
    let mut preprocessing = Vec::with_capacity(n);
    let mut decoding = Vec::with_capacity(n);
    let mut changed = 0;
    for _ in 0..n {
        let x = run()?;
        ensure!(
            x.backend == first.backend,
            "backend changed during benchmark"
        );
        if x.tokens != first.tokens {
            changed += 1;
        }
        preprocessing.push(x.preprocessing_ms);
        decoding.push(x.decoding_ms);
        totals.push(x.total_ms);
        inference.push(x.inference_ms);
    }
    let rtf = totals.iter().sum::<f64>() / n as f64 / first.audio_duration_ms;
    Ok(json!({
        "model_load_ms": load,
        "shader_init_ms": null,
        "threads": threads,
        "requested_precision": requested,
        "warmup": warmup,
        "warmup_ms": warmup_ms,
        "different_warmup_token_runs": warmup_changed,
        "iterations": n,
        "first": first,
        "inference": stats(&inference),
        "total": stats(&totals),
        "samples_ms": {
            "inference": inference,
            "total": totals,
            "preprocessing": preprocessing,
            "decoding": decoding
        },
        "real_time_factor": rtf,
        "speed_x": 1./rtf,
        "different_token_runs": changed,
        "memory_pool": r.memory_pool()?
    }))
}
fn read_pcm(mut reader: impl Read, mut push: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
    let mut bytes = [0; 3200];
    let mut carry = 0;
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    loop {
        let count = match reader.read(&mut bytes[carry..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            ensure!(carry == 0, "truncated PCM16 sample at EOF");
            return Ok(());
        }
        let (pairs, tail) = bytes[..carry + count].as_chunks::<2>();
        samples.clear();
        samples.extend(pairs.iter().map(|&b| i16::from_le_bytes(b) as f32 / 32768.));
        carry = tail.len();
        if let Some(&byte) = tail.first() {
            bytes[0] = byte;
        }
        push(&samples)?;
    }
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let dir = args.model_dir;
    let output = match args.command {
        Command::Devices => json!(list_devices()?),
        Command::Stream {
            interval_ms,
            options,
        } => {
            let recognizer = Recognizer::new(options.config(dir)?)?;
            let mut stream = recognizer.stream(interval_ms)?;
            let mut out = io::stdout().lock();
            let mut emit = |events: Vec<StreamEvent>| -> Result<()> {
                for event in events {
                    if args.json {
                        writeln!(out, "{}", serde_json::to_string(&event)?)?;
                    } else if interval_ms == 0 {
                        writeln!(out, "{}", event.text)?;
                    } else {
                        let kind = if event.is_final { "final" } else { "partial" };
                        writeln!(out, "[{kind} {}] {}", event.segment, event.text)?;
                    }
                    out.flush()?;
                }
                Ok(())
            };
            read_pcm(io::stdin().lock(), |pcm| emit(stream.push(pcm)?))?;
            return emit(stream.finish()?);
        }
        Command::Info => {
            json!({
                "name": "SenseVKoice",
                "version": env!("CARGO_PKG_VERSION"),
                "model_dir": dir,
                "weights_bytes": dir.join("model.safetensors").metadata().ok().map(|m|m.len()),
                "cpu": "Burn Flex",
                "gpu": "Burn WGPU Vulkan"
            })
        }
        Command::Transcribe { input, options } => {
            let t = Recognizer::new(options.config(dir)?)?.transcribe_file(input)?;
            if !args.json {
                println!("{}", t.text);
                eprintln!(
                    "{} {} {:?} | {:.2} ms | RTF {:.4}",
                    t.backend, t.device, t.precision, t.total_ms, t.real_time_factor
                );
                if t.int8_projections {
                    eprintln!("Intel mixed INT8 projections");
                }
                if let Some(e) = t.fallback_reason {
                    eprintln!("Fallback: {e}");
                }
                return Ok(());
            }
            json!(t)
        }
        Command::Benchmark {
            input,
            warmup,
            iterations,
            all_devices,
            options,
        } => {
            let input = input.unwrap_or_else(|| dir.join("zh.wav"));
            let mut c = options.config(dir)?;
            if all_devices {
                if c.intel_int8 {
                    bail!("--intel-int8 requires a single Intel device");
                }
                let mut configs = vec![(Device::Cpu, Precision::Fp32)];
                for a in list_devices()? {
                    configs.push((Device::Vulkan(a.index), Precision::Fp32));
                    if a.fp16 {
                        configs.push((Device::Vulkan(a.index), Precision::Fp16));
                    }
                }
                let mut out = Vec::new();
                for (device, precision) in configs {
                    c.cpu_fallback = false;
                    c.device = device;
                    c.precision = precision;
                    let report=benchmark(c.clone(),&input,warmup,iterations).unwrap_or_else(|e|{json!({"device": c.device, "precision": precision, "error": format!("{e:#}")})});
                    out.push(report);
                }
                json!(out)
            } else {
                benchmark(c, &input, warmup, iterations)?
            }
        }
    };
    if args.json {
        println!("{output}")
    } else {
        println!("{}", serde_json::to_string_pretty(&output)?)
    }
    Ok(())
}
#[test]
fn nearest_rank() {
    assert_eq!(stats(&[3., 1., 2.])["p50_ms"], 2.);
}

#[test]
fn timing_series_preserves_order_and_tail() {
    let times: Vec<_> = (1..=30).rev().map(f64::from).collect();
    let report = stats(&times);
    assert_eq!(times[0], 30.);
    assert_eq!(report["p50_ms"], 15.);
    assert_eq!(report["p95_ms"], 29.);
    assert_eq!(report["p95_minus_p50_ms"], 14.);
    assert_eq!(report["max_ms"], 30.);
    assert_eq!(report["p99_ms"], 30.);
    assert_eq!(stats(&[9.])["p95_minus_p50_ms"], 0.);
}

#[test]
fn pcm_byte_boundaries() {
    let mut samples = Vec::new();
    let input = (&[0u8][..]).chain(&[128, 255, 127, 0, 0][..]);
    read_pcm(input, |block| {
        samples.extend_from_slice(block);
        Ok(())
    })
    .unwrap();
    assert_eq!(samples, [-1., 32767. / 32768., 0.]);
    assert!(read_pcm(&[0u8][..], |_| Ok(())).is_err());
}
