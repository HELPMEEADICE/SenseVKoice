# Benchmark reproduction

Run in the workspace root with the model and sample prepared. The Python benchmark dependencies are development-only.

## Setup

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

## Repeated Intel requests

Build the `frames` example with `cargo build --release --locked --example frames` in each checkout. Save the earlier executable as `scratch/before.exe`. After preparing the fixtures, run these commands from the newer checkout.

```powershell
$env:RAYON_NUM_THREADS='4'
python tools/bench/idle.py scratch/before.exe target/release/examples/frames.exe scratch/idle.csv
python tools/bench/resident.py scratch/before.exe target/release/examples/frames.exe scratch/hot.jsonl --device Intel --input scratch/10.wav --exact --pairs 110 --warmup 0
```

`idle.py` runs six blocks of 20 measured requests per configuration on the 10-second WAV. It compares the baseline, the new default and the new build with `SVK_INTEL_KEEP_ALIVE_MS=350`. Each block uses a different order. Only one process stays open, and the first prediction establishes the expected uncollapsed frame IDs. Every measured request follows a 300 ms sleep. Override the defaults with `--input`, `--blocks`, `--samples`, `--gap-ms` and `--keep-alive-ms`. Confirm the selected device is an integrated Intel GPU supporting the FP16 subgroup path. Unset `SVK_PORTABLE` and `SVK_WIDE_ACCUM` before measuring.

`resident.py` alternates two live processes and reports their paired measurements. Leave `SVK_INTEL_KEEP_ALIVE_MS` unset here. With `--gap-ms`, the `waits_ms` array records the actual sleeps before the timed predictions in the same before/after order as `pairs_ms`. Both scripts time model prediction separately from the sleep, file loading and feature extraction. They use nearest-rank P95 and P99 and refuse to overwrite an output file.

## Compare two NVIDIA builds

Save both release executables under separate paths. Use a fresh output filename for each comparison.

```sh
python tools/bench/paired.py scratch/before.exe scratch/after.exe scratch/nv5.jsonl --device NVIDIA --input scratch/5.wav --precision fp16 --pairs 4 --warmup 5 --iterations 30 --verify
```

Each pair runs both executables in alternating order. The summary shows the median of each build's per-process percentiles and the median percentage reduction across pairs. Positive reductions mean lower latency. The JSONL retains startup costs and the full CLI reports. With `--verify`, each process must use the same device and match the first baseline's audio duration, tokens, text, language, emotion and events. The script also rejects reported fallback and token changes during measured iterations.

To compare loading plus first transcription, supply a new directory with
`--startup-cache`. The script isolates the two application caches, prints
the first pair separately and summarizes all subsequent launches. The
driver's own cache may already contain compiled pipelines. The sum uses
`model_load_ms + first.total_ms` for each process before taking medians.

```sh
python tools/bench/paired.py scratch/before.exe scratch/after.exe scratch/startup.jsonl --device NVIDIA --precision fp32 --input scratch/10.wav --pairs 13 --warmup 0 --iterations 4 --verify --startup-cache scratch/nv-cache
```

## Sustained 5-second NVIDIA check

```sh
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/sustained.jsonl --pairs 3 --warmup 10 --iterations 200 --verify
python tools/bench/check_nv5.py scratch/sustained.jsonl
python -X utf8 tests/multilingual.py --device NVIDIA --verify
```

The check requires a complete alternating run with matching recognition and a nearest-rank end-to-end P95 strictly below 20 ms in **every** candidate process. Pooled percentiles are descriptive. Pass matching `--pairs` and `--iterations` to both scripts if changing the run length. Loading, first inference and warmup are excluded. The multilingual check compares the release CLI's GPU outputs against CPU on five examples in two language modes. Agreement does not establish corpus error rates.

For longer runs, add `--window 200` to check every consecutive 200 requests within each process. A single candidate window with P95 at or above 20 ms fails the check. Add `--sustained path/to/benchmark.json` to also check a separate candidate CLI run with the same input, device, thread count and warmup. That run is reported separately from the paired percentiles. Run `python tools/bench/test_check_nv5.py` for the offline gate tests.

## Native engine regression suite

Keep the old and new release executables under separate paths. Run from the project root. Install the benchmark dependencies listed above, generate fixtures, prepare the five WAVs using the multilingual script, and export both PyTorch captures with the updated exporter in this tree. The Chinese and Korean features must be the same files for each build. Use scratch/audio/cmvn.f32 and scratch/koa/cmvn.f32, respectively. Each output directory must be new.

```powershell
python tools/reference/export.py scratch/model.py models/sensevoice-small scratch/audio/cmvn.f32 scratch/pytorch/audio
python tools/reference/export.py scratch/model.py models/sensevoice-small scratch/koa/cmvn.f32 scratch/pytorch/koa
python tools/bench/native_matrix.py scratch/original.exe scratch/base
python tools/bench/native_matrix.py target/release/sensevkoice.exe scratch/new
python tools/bench/native_summary.py scratch/new --reference scratch/base
python tools/bench/native_replay.py scratch/original.exe scratch/replay-base
python tools/bench/native_replay.py target/release/sensevkoice.exe scratch/replay-new --reference scratch/replay-base
python tools/bench/native_trace.py scratch/original-compare.exe scratch/base/devices.json scratch/pytorch scratch/trace-base --legacy
cargo build --release --locked -p sensevkoice-model --example compare
python tools/bench/native_trace.py target/release/examples/compare.exe scratch/new/devices.json scratch/pytorch scratch/trace-new
./tools/bench/wddm.ps1 scratch/original.exe scratch/wddm-base
./tools/bench/wddm.ps1 target/release/sensevkoice.exe scratch/wddm-new
```

The matrix repeats the resampled Chinese fixture to the requested duration. Each cell launches a separate process with one first inference, five warmups and 30 measured calls. The default CPU thread count is four. Use --cases or --seconds to isolate a regression. The summary reports positive latency reduction for faster candidates. Use paired.py to retest borderline changes. Replay checks both language modes, ITN-off Chinese and the sequence of all partial and final events from stdin. Trace runs include a separate check of uninstrumented prediction. The original compare executable emits 212 tensors and lacks the final norm hook. The new exporter and compare program include 213. WDDM values are sampled per PID and adapter, in separate runs, so a missed allocation can underestimate the true peak. Dedicated and shared peaks can occur at different times.

### Repeated streaming

Feed 5 s of mono, 16 kHz PCM16 from scratch/5.wav followed by 1 s of silence for each utterance. The script writes 100 ms chunks as fast as the child can consume them and times each final event. Timing includes backpressure, partial inference and JSON parsing. The first utterance includes process initialization. A single CLI process then receives five warmups and 30 timed utterances. Each event sequence is compared with the same utterance in the original run. One-shot replay separately checks EOF on the unmodified waveform.

```sh
python tools/bench/native_stream.py scratch/original.exe scratch/stream-base
python tools/bench/native_stream.py target/release/sensevkoice.exe scratch/stream-new --reference scratch/stream-base
```

### Process GPU memory on Windows

The PowerShell counter sampler may miss fast processes. For closer sampling,
use the Windows PDH API with a 25 ms pause between queries. These runs are
separate from the latency matrix. Compare dedicated and shared peak counters
individually because they need not peak together.

```powershell
python tools/bench/native_wddm.py scratch/original.exe scratch/memory-old.csv
python tools/bench/native_wddm.py target/release/sensevkoice.exe scratch/memory-new.csv
```

### Serialized original versus native runs

Use the two release binaries and a single set of 16 kHz PCM16 WAVs produced
by native_matrix.py. Run one command at a time after builds and validation
have finished. Use a fresh output directory for each run. Keep the same
power settings and leave the driver cache intact. Set RAYON_NUM_THREADS to
4 for GPU runs. CPU runs use the explicit thread count in each case name.

```powershell
$env:RAYON_NUM_THREADS = 4
python tools/bench/paired_matrix.py scratch/original.exe target/release/sensevkoice.exe scratch/fixtures scratch/paired-intel --cases Intel-int8 Intel-fp16 --seconds 5 1 10 --pairs 3
```

With all options omitted the tool runs three pairs for every device and
duration. Each pair uses separate processes in opposite order to the previous
pair. The first program also alternates between durations. Each process runs a
first inference, five warmups and 30 samples. The harness checks the CPU load
and process list before launch. It rejects driver or backend fallback, unstable
tokens, changed transcripts or labels, incorrect precision, length or thread
count. Review runs.csv alongside the original JSON for each process. The
other_cpu_pct column estimates background CPU usage from system and child
process times. On Windows, scheduler accounting and sampling resolution make
this an approximation. The guard cannot prevent background desktop activity
after launch. Keep all slow samples. Compare medians of run means separately
from the median of run P50s and P95s.
