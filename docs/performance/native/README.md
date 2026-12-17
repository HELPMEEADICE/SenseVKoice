# Original instrumented trace

Build and preserve the unmodified CLI from commit 84fbec5e first. Only in that original checkout, apply original-trace.patch with git apply and build the compare example. This adds one observation before the CTC precision cast and saves little-endian validation tensors when SVK_DUMP is set. The archived CLI and timing runs do not contain these changes.

From the current workspace with PyTorch references prepared as in tools/bench/README.md, run the following commands. Use a different output directory for each run.

```powershell
python tools/bench/native_trace.py scratch/original-compare.exe scratch/base/devices.json scratch/pytorch scratch/base-vs-pytorch --dump scratch/dump
python tools/bench/native_trace.py target/release/examples/compare.exe scratch/new/devices.json scratch/dump scratch/new-vs-base --per-case
```

The second command compares the same device and precision for each sample. Use the original uninstrumented compare executable with --legacy only when a 212-tensor PyTorch comparison is wanted. The full run requires all 213 named tensors and the original cosine thresholds. It can exit with errors for INT8 or FP16. Preserve all failures and inspect failures.json and individual logs.
