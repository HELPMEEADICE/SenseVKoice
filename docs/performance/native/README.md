# Original instrumented trace

Build and preserve the unmodified CLI from commit 84fbec5e first. Only in that original checkout, apply original-trace.patch with git apply and build the compare example. This adds one observation before the CTC precision cast and saves little-endian validation tensors when SVK_DUMP is set. The archived CLI and timing runs do not contain these changes.

From the current workspace with PyTorch references prepared as in tools/bench/README.md, run the following commands. Use a different output directory for each run.

```powershell
python tools/bench/native_trace.py scratch/original-compare.exe scratch/base/devices.json scratch/pytorch scratch/base-vs-pytorch --dump scratch/dump
python tools/bench/native_trace.py target/release/examples/compare.exe scratch/new/devices.json scratch/dump scratch/new-vs-base --per-case
```

The second command compares the same device and precision for each sample. Use the original uninstrumented compare executable with --legacy only when a 212-tensor PyTorch comparison is wanted. The full run requires all 213 named tensors and the original cosine thresholds. It can exit with errors for INT8 or FP16. Preserve all failures and inspect failures.json and individual logs.

## Original measurements on 2026-12-18

Commit 84fbec5e5d766984e24e5774cf8921863643dcad was built on Windows x86_64 with MSYS2 UCRT64 Cargo 1.100.0. The machine reports an i9-14900HX, Intel integrated graphics and an NVIDIA GeForce RTX 5080 Laptop GPU. A fresh target directory and cached crate downloads were used. Running `cargo build --release --locked` took 214.006 seconds elapsed. The original CLI occupies 214,512,982 bytes and the copy processed with GNU strip occupies 118,233,088 bytes. Original unstripped SHA-256 is `282db7ec2ae7c4da4e79ddfb8cd63a9bbf8df20c3b2df6adff3a98a4c0fc9562`. The FP32 and mixed FP16 SafeTensors files occupy 936,100,028 and 472,608,398 bytes respectively.

[All 2,556 original tensor comparisons](original-trace.csv) use fresh PyTorch exports on the same 94 Chinese and 77 Korean CMVN rows. The conditioning rows yield 98 and 81 CTC frames. Every traced and untraced prediction matched the PyTorch collapsed sequence. Frame counts were identical between trace and predict. Values of 1 in this table are rounded to the original CSV precision.

| Backend | zh frames | ko frames | zh min cosine | ko min cosine |
|---|---:|---:|---:|---:|
| CPU FP32 | 98/98 | 81/81 | 1 | 1 |
| NVIDIA FP32 | 98/98 | 81/81 | 1 | 1 |
| NVIDIA FP16 | 98/98 | 81/81 | 0.9999972951 | 0.9999985525 |
| Intel FP32 | 98/98 | 81/81 | 1 | 1 |
| Intel FP16 | 98/98 | 81/81 | 0.9998721157 | 0.9999495460 |
| Intel INT8 | 98/98 | 80/81 | 0.9922507603 | 0.9983000187 |

[Original tokens, text, tags and stream events](original-recognition.jsonl) cover five clips in both auto and forced-language modes, a separate Chinese ITN-off request, and stdin streaming. All six configurations completed 12 requests each. The original Intel mixed INT8 mode differs from CPU on both Japanese and Cantonese in both language modes. Compare each candidate with its own original mode. These measurements test implementations for agreement and cannot establish corpus accuracy.

Use this command to replay the six archived modes without building the original CLI. It checks the requested mode, including mixed INT8, before comparing the recognition fields.

```powershell
python tools/bench/native_replay.py target/release/sensevkoice.exe scratch/replay-current --reference docs/performance/native/original-recognition.jsonl --cases cpu-4 NVIDIA-fp16 NVIDIA-fp32 Intel-fp16 Intel-int8 Intel-fp32
```

## Baseline GPU timings

[25 GPU measurements](original-gpu.csv) cover 1, 5, 10, 30 and 60 seconds. Each row uses a fresh process, an initial transcribe, five warmups and 30 test calls. Durations, run counts, CLI-reported precision, backend stability and token stability were checked. Timings use nearest-rank percentiles, mean RTF includes preprocessing and decoding, and working-set peaks are sampled in MiB. Original NVIDIA has no exposed INT8 mode. The 60-second fixture goes through the CLI's two default 30-second segments.

The 5- and 60-second results are from the first pass. Some measurements for other durations overlapped other tasks on the same GPU, so the entire 1/10/30-second subset was repeated with exclusive GPU use. [First pass](original-gpu-overlap.csv) and [intermediate repeat](original-gpu-repeat.csv) are kept separately. The host also ran builds or CPU recognition during some GPU tests. Laptop power sharing, driver cache state and background load can affect first-use times and tail latency. Recheck close results in alternating pairs.
