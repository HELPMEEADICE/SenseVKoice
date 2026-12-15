# Intel projection kernel tuning

Windows GNU, 2026-12-16. The synchronized operation profile of the five-second clip localized about 78% of Intel inference wall time to the linear projections. Burn 0.22 without the autotune feature calls CubeK's default strategy. In cubek-matmul 0.3.0, strategy.rs tries SimpleCyclicCmma and uses SimpleUnit if the accelerated routine is unavailable. Shader FP16 support alone does not establish support for cooperative matrix multiplication. The measurements do not establish which routine was selected by the driver.

The initial [specialized kernel](../../crates/sensevkoice-model/src/intel/matmul.rs) uses contiguous rows, FP32 accumulation, FP32 or FP16 storage, bias and optional ReLU. Each 16 × 4 workgroup computes 32 × 64 output values. K advances in tiles of 8. Each invocation stages one four-element vector of A and two of B in workgroup memory. It accumulates eight four-element vectors. Edge invocations reach both barriers. The final stores mask partial rows and vectors. The caller must bind A at exact length, provide K divisible by 8 and pad CTC width to 25,056. The padded class must be excluded from decoding.

## Candidate comparison

An isolated WGPU 30 Vulkan harness measured a register-only version and the workgroup-memory version. Both compute A × B + bias followed by ReLU for M = 87. All elements were 1/32 and every output was verified on first readback. After that first dispatch, each trial queued 12 identical dispatches within one compute pass, timed queue submission through device poll completion and divided by 12. The table shows the median of three trials for each of two process launches, in milliseconds per dispatch. Buffer initialization, pipeline creation and verification readback are excluded. These hot-cache, batched timings cannot be directly divided into single-dispatch Burn timings to infer model speedup.

| GPU | K × N | Storage | Register only, runs 1 / 2 | Shared, runs 1 / 2 |
|---|---|---|---:|---:|
| Intel RaptorLake-S Mobile | 512 × 2048 | FP32 | 0.850 / 0.813 | 0.613 / 0.505 |
| Intel | 512 × 2048 | FP16 | 0.946 / 0.436 | 0.707 / 0.397 |
| Intel | 2048 × 512 | FP32 | 0.843 / 0.800 | 0.709 / 0.535 |
| Intel | 2048 × 512 | FP16 | 0.798 / 0.494 | 0.651 / 0.445 |
| RTX 5080 Laptop | 512 × 2048 | FP32 | 0.047 / 0.046 | 0.042 / 0.041 |
| RTX 5080 Laptop | 512 × 2048 | FP16 | 0.046 / 0.047 | 0.044 / 0.037 |
| RTX 5080 Laptop | 2048 × 512 | FP32 | 0.143 / 0.157 | 0.147 / 0.153 |
| RTX 5080 Laptop | 2048 × 512 | FP16 | 0.174 / 0.171 | 0.137 / 0.145 |

The shared variant improved both Intel shapes in both trials. The variation between launches, particularly on Intel FP16, warrants end-to-end checks with the full set of weights. These measurements concern the Intel tile. The final NVIDIA implementation uses a 16 × 64 tile, four output rows per invocation and a K step of 16. See the [complete runs](OPTIMIZATION.md). Both variants widen operands to FP32 when staging in workgroup memory.

## Correctness

A separate Intel run checked the final generated WGSL using deterministic positive and negative 1/32 inputs and biases. For M = 87 and K × N in {560 × 1536, 512 × 2048, 2048 × 512, 512 × 25056}, every row, every 29th column and the final column matched the CPU integer-scaled dot product, bias and ReLU bit-for-bit in both precisions. The CTC case exercised a partial final workgroup. These exact binary fractions isolate indexing errors. Model alignment on real inputs is a separate test.
