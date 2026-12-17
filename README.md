# SenseVKoice

[简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Accuracy](docs/ACCURACY.md) · [Benchmarks](docs/BENCHMARK.md)

Offline SenseVoice Small inference in Rust. VK stands for Vulkan. One Burn model runs on WGPU Vulkan or Flex CPU. A loaded recognizer keeps all 70 encoder blocks resident across calls. There is no network request, Python runtime, CUDA, PyTorch or ONNX Runtime on the native inference path.

## Vulkan acceleration

The default encoder uses custom WGSL on the same Vulkan device and queue as Burn. Check `encoder` in the JSON result. Set `SVK_BURN_ONLY=1` before creating the recognizer to select the original Burn implementation. Unset the variable to restore WGSL. On Intel and NVIDIA, `resident: true` means only the final frame IDs are read back during prediction. When `subgroup_fp16` is true, supported Intel projections accumulate in FP16. Set `SVK_WIDE_ACCUM=1` before creating the recognizer to retain FP32 accumulation with half storage. Unset the variable to restore the faster path. See [performance and parity](docs/performance/ROUND3.md).

After converting the checkpoint, optionally run `python tools/pack/pack.py models/sensevoice-small` for faster mixed-precision loading. Keep the FP32 file for CPU fallback and regenerate the packed copy when replacing weights. See [packing and hashes](docs/performance/NVIDIA.md).

## Build and prepare weights

Use recent stable Rust with a native linker. A Vulkan driver is needed for GPU execution. On Windows use Visual Studio C++ Build Tools with Rust MSVC, or a matching MinGW-w64 toolchain. This checkout was exercised with MSYS2 UCRT64. Build from the repository root.

```sh
cargo build --release --locked
```

Review the [upstream model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE). In a separate Python 3.11+ conversion environment with curl available, run the following once. The sample is optional. The downloader checks the SHA-256 of each pinned upstream file and preserves mismatched existing files.

```sh
python -m pip install torch numpy sentencepiece safetensors soundfile
python tools/download.py --sample
python tools/convert/convert.py models/sensevoice-small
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

Device indices follow WGPU enumeration. A unique case-insensitive name substring such as NVIDIA also works. Auto prefers a discrete GPU, then integrated, then CPU. Explicit GPU requests fail on startup errors unless --cpu-fallback is given. Unsupported FP16 falls back to FP32. Inspect the actual backend, device and precision in JSON. Use auto, zh, en, ja, ko or yue. Long files are segmented in memory.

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

For normalized mono samples call engine.transcribe_pcm(&samples, 16000). For signed 16-bit samples use transcribe_i16. Use list_devices() for inventory. The model is shared safely and calls serialize per recognizer. On Windows GNU, **also apply the final link flag in [build.rs](build.rs) to your host binary** to retain CubeCL registration tables. See [decisions](docs/DECISIONS.md).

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

The last test needs the converted model and sample. See [audio tests](docs/audio/README.md), [numerical comparisons](docs/model/README.md) and [Vulkan details](docs/performance/VULKAN.md). SenseVKoice is licensed under the [GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`). Copyright © 2026 SenseVKoice contributors. Weights and audio are separate upstream assets. See [attribution](docs/DECISIONS.md).

## Intel mixed INT8

Use `--device Intel --precision fp16 --intel-int8` with `transcribe` or `benchmark`, or `.precision(Precision::Fp16).intel_int8(true)` on the Rust builder. The recognizer packs the existing weights on the GPU at load time. This opt-in path requires Intel Vulkan FP16 and subgroups. Quantization can change predictions. JSON reports base floating precision and a separate `int8_projections` flag for the active model. See [alternating benchmarks and accuracy](docs/performance/ROUND4.md).
