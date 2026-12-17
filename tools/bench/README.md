# Benchmark reproduction

Run in the workspace root with the model and sample prepared. The Python benchmark dependencies are development-only.

```sh
python -m pip install scipy soundfile psutil sherpa-onnx==2.0.4
python tools/bench/fixtures.py
cargo build --release --locked
```

The INT8 reference is the [k2-fsa 2024-07-17 release](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2). Verify the archive SHA-256 f6b2a72ebcb1ac7a764d4cfccd886e6bcb2a95c4657c2199d0ba95ed4b9ea71a. Extract model.int8.onnx and tokens.txt into scratch/. The ONNX SHA-256 is c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51.

```sh
python tools/bench/suite.py
python tools/bench/report.py
```

The suite calls a fresh CLI process per combination. Windows samples peak working set every 50 ms. Linux samples current RSS and keeps the maximum. The CLI reports allocator statistics where supported. WDDM counters are sampled in a separate run to avoid distorting timing. See [Vulkan](../../docs/performance/VULKAN.md).

## Compare two NVIDIA builds

Save both release executables under separate paths. Use a fresh output filename for each comparison.

```sh
python tools/bench/paired.py scratch/before.exe scratch/after.exe scratch/nv5.jsonl --device NVIDIA --input scratch/5.wav --precision fp16 --pairs 4 --warmup 5 --iterations 30 --verify
```

Each pair runs both executables in alternating order. The summary shows the median of each build's per-process percentiles and the median percentage reduction across pairs. Positive reductions mean lower latency. The JSONL retains startup costs and the full CLI reports. With `--verify`, each process must use the same device and match the first baseline's audio duration, tokens, text, language, emotion and events. The script also rejects reported fallback and token changes during measured iterations.

## Sustained 5-second NVIDIA check

```sh
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/sustained.jsonl --pairs 3 --warmup 10 --iterations 200 --verify
python tools/bench/check_nv5.py scratch/sustained.jsonl
python -X utf8 tests/multilingual.py --device NVIDIA --verify
```

The check requires a complete alternating run with matching recognition and a nearest-rank end-to-end P95 strictly below 20 ms in **every** candidate process. Pooled percentiles are descriptive. Pass matching `--pairs` and `--iterations` to both scripts if changing the run length. Loading, first inference and warmup are excluded. The multilingual check compares the release CLI's GPU outputs against CPU on five examples in two language modes. Agreement does not establish corpus error rates.

For longer runs, add `--window 200` to check every consecutive 200 requests within each process. A single candidate window with P95 at or above 20 ms fails the check. Add `--sustained path/to/benchmark.json` to also check a separate candidate CLI run with the same input, device, thread count and warmup. That run is reported separately from the paired percentiles. Run `python tools/bench/test_check_nv5.py` for the offline gate tests.
