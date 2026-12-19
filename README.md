# SenseVKoice

[简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Accuracy](docs/ACCURACY.md) · [Benchmarks](docs/BENCHMARK.md)

Offline SenseVoice Small inference in Rust. VK stands for Vulkan. A recognizer keeps all 70 SANM blocks resident on CPU or GPU. CPU inference uses FP32 with runtime SIMD dispatch. The optional Vulkan path loads the system driver dynamically and runs embedded SPIR-V. No network, Python, CUDA or model framework is required for inference.

## Vulkan acceleration

The JSON field `encoder` is `native` for CPU and `spirv` for Vulkan. With `resident: true`, prediction reads back only frame IDs. Intel FP16 subgroup projections can use half accumulation. Set `SVK_WIDE_ACCUM=1` before creating the recognizer for wider accumulation. See [architecture and shader development](docs/ARCHITECTURE.md).

The default download includes packed weights for faster mixed-precision loading. Keep the FP32 file for CPU fallback. If you replace the weights yourself, remove the old packed copy and regenerate it with `python tools/pack/pack.py models/sensevoice-small`. See [packing and hashes](docs/performance/NVIDIA.md).

On NVIDIA, the recognizer saves the Vulkan driver's pipeline cache in the user's local cache directory on shutdown. This can speed up the first prediction in a new process. Set `SVK_PIPELINE_CACHE_DIR=off` to disable persistence or specify an absolute directory writable only by the current user. See [pipeline cache behavior](crates/sensevkoice-model/src/vulkan/README.md#nvidia-startup).

For a resident Intel integrated GPU running FP16 with roughly 300 ms between requests, try `SVK_INTEL_KEEP_ALIVE_MS=350` before creating the recognizer. This optional mode periodically clears a private 2 MiB GPU buffer between requests to limit slowdowns from reduced clocks. It increases GPU activity and power use. The default is off. See [Intel request gaps](crates/sensevkoice-model/src/vulkan/README.md#intel-request-gaps).

## Build and prepare weights

Use recent stable Rust with a native linker. A Vulkan driver is needed for GPU execution. On Windows use Visual Studio C++ Build Tools with Rust MSVC, or a matching MinGW-w64 toolchain. This checkout was exercised with MSYS2 UCRT64. Build from the repository root.

```sh
cargo build --release --locked
```

Review the [upstream model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE). Use Python 3.11+ to download the ready-to-run model from [ModelScope](https://www.modelscope.cn/models/HELPMEEADICE/SenseVoiceSmall-SenseVKoice-Safetensors). The default download includes FP32 and mixed FP16 weights, the vocabulary and normalization parameters (about 1.41 GB total). It needs only the Python standard library and requires no manual conversion.

```sh
python tools/download.py
```

The script pins the model revision and checks SHA-256 hashes. It skips verified files and stops without overwriting mismatched files. For manual conversion, `python tools/download.py --original` fetches the original inputs from Hugging Face.

To try the Chinese sample below, download it from Hugging Face and generate a WAV file. Skip this step if you have your own WAV.

```sh
python -m pip install soundfile numpy
python tools/download.py --sample
```

To deploy offline, copy the executable and three files from models/sensevoice-small into the destination model directory. The files are model.safetensors, am.mvn and tokens.txt. Pass --model-dir to override the default. Use PCM16 or float32 WAV, with channels averaged before recognition.

## CLI

```sh
target/release/sensevkoice devices --json
target/release/sensevkoice info
target/release/sensevkoice transcribe models/sensevoice-small/zh.wav
target/release/sensevkoice transcribe test.wav --backend vulkan --device 0 --precision fp16 --language auto --json
target/release/sensevkoice transcribe test.wav --backend cpu --threads 4 --no-itn
target/release/sensevkoice benchmark --input test.wav --warmup 5 --iterations 30 --all-devices --json
```

Device indices follow Vulkan enumeration. A unique case-insensitive name substring such as NVIDIA also works. Auto prefers a discrete GPU, then integrated, then CPU. Explicit GPU requests fail on startup errors unless --cpu-fallback is given. Unsupported FP16 falls back to FP32. Inspect the actual backend, device and precision in JSON. Use auto, zh, en, ja, ko or yue. Long files are segmented in memory.

## Streaming

`stream` reads raw 16 kHz mono signed little-endian PCM16 from stdin. Use FFmpeg to simulate live input in Windows cmd.exe (use a binary-safe pipe) or a POSIX shell.

```sh
ffmpeg -loglevel error -re -i models/sensevoice-small/zh.wav -ar 16000 -ac 1 -f s16le - | target/release/sensevkoice stream --json
```

Each JSON line replaces the previous text for that segment. Append only final results to a permanent transcript. Close stdin to commit the tail. Omit `--json` for labeled lines or add `--interval-ms 0` for finals only.

```json
{"segment":0,"is_final":false,"text":"开放时间早上9点。"}
{"segment":0,"is_final":true,"text":"开放时间早上9点至下午5点。"}
```

The offline model reprocesses the current segment every 800 ms of audio by default. Larger intervals reduce compute. A simple energy gate starts after 60 ms above about −50 dBFS and commits after 600 ms of quiet, at 10 seconds or at EOF. Quiet voices can be missed and forced cuts can split words.

In Rust, create `let mut stream = recognizer.stream(800)?;`, call `stream.push(&samples)?` for each normalized mono 16 kHz f32 chunk, then `stream.finish()?`. Both return a vector of events. Inference is synchronous, so run it outside real-time audio callbacks.

## Rust

Use a path dependency on crates/sensevkoice. The [runnable example](crates/sensevkoice/examples/recognize.rs) also shows the configuration builder.

```rust
use sensevkoice::{Recognizer, RecognizerConfig};
fn main() -> anyhow::Result<()> {
    let engine = Recognizer::new(RecognizerConfig::default())?;
    let result = engine.transcribe_file("test.wav")?;
    println!("{} ({:?})", result.text, result.inference_time);
    Ok(())
}
```

For normalized mono samples call engine.transcribe_pcm(&samples, 16000). For signed 16-bit samples use transcribe_i16. Use list_devices() for inventory. The model is shared safely and calls serialize per recognizer.

## Optional bindings

Run `cargo build --release -p sensevkoice-c -p sensevkoice-python`. The [C header](bindings/c/sensevkoice.h) defines a one-shot API. Each call creates an engine. Free the returned JSON string with svk_free. The Python module supports reuse. Copy sensevkoice_py.dll to sensevkoice_py.pyd on Windows or libsensevkoice_py.so to sensevkoice_py.so on Linux in your Python import path.

```python
import json, sensevkoice_py
engine = sensevkoice_py.Engine("models/sensevoice-small")
print(json.loads(engine.transcribe("test.wav"))["text"])
```

## Validation

```sh
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets
cargo test --workspace
cargo test --release -p sensevkoice --test real -- --ignored
```

The ignored integration suite needs the model, zh.wav and Intel Vulkan FP16 with subgroup and integer dot support. See [audio tests](docs/audio/README.md), [numerical comparisons](docs/model/README.md), [Vulkan kernel development](crates/sensevkoice-model/src/vulkan/README.md) and [native measurements](docs/performance/native/RESULTS.md). SenseVKoice is licensed under the [GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`). Copyright © 2026 SenseVKoice contributors. Weights and audio are separate upstream assets. See [attribution](docs/DECISIONS.md).

## Intel mixed INT8

Use `--device Intel --precision fp16 --intel-int8` with `transcribe` or `benchmark`, or `.precision(Precision::Fp16).intel_int8(true)` on the Rust builder. The recognizer packs the existing weights on the GPU at load time. This opt-in path requires Intel Vulkan 1.3, FP16, subgroup operations and signed integer dot products. Quantization can change predictions. JSON reports base floating precision and a separate `int8_projections` flag for the active model. See [current regression results](docs/performance/native/RESULTS.md) and the [original quantization study](docs/performance/ROUND4.md).
