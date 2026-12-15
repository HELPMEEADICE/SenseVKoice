# Intel subgroup projection experiments

On the RaptorLake-S Mobile Graphics Controller, WGPU exposed shader-f16, subgroup operations and a minimum subgroup size of eight. This permitted testing a register-based row-major projection. One workgroup contains 16 invocations. Each computes eight rows and four adjacent columns. The grid covers 8 × 64 outputs per group. Every subgroup loads eight rows of A, then broadcasts individual four-element vectors within the subgroup. B is loaded from consecutive columns. Bias and optional ReLU are applied in FP32 before rounding to half. No shared-memory barriers are required. A partial last row tile replicates the final valid input row and masks output stores.

The candidate requires N divisible by 64, K divisible by eight, and exact-size input bindings. All participating invocations must reach the subgroup broadcasts. For an unsupported adapter use the tiled projection. Accumulating a long sum in FP16 can overflow or lose low-order terms. Check the real model and retain higher precision for sensitive layers.

## Microbenchmarks

These are development measurements from independent WGPU Vulkan dispatches on Windows, 2026-12-16. They diagnose projection costs. Use the full-model benchmark for latency. M = 87 includes four conditioning frames. The kernels add bias and apply ReLU. The input and weights are repeated 1/32 values. Each dispatch group reuses the same weights, unlike consecutive model layers. Timing starts at submission and ends after device polling, with encoding outside the timed region. A warm dispatch checks every output. Results below are median milliseconds per dispatch from groups of five submissions, each containing twelve dispatches. Frequency and other workloads were uncontrolled.

| K × N | Single FP16 sum | Two alternating FP16 sums | Single FP16 sum again |
|---|---:|---:|---:|
| 512 × 2048 | 0.4061 | 0.4118 | 0.4027 |
| 2048 × 512 | 0.2913 | 0.3231 | 0.2985 |

The table shows the last three adjacent variants of each sweep. Each loop processes eight K elements. The two-sum variant separates the first and last four products, then adds the two sums in FP32. It cost more in both comparisons. Four sums and an unroll of 16 exceeded 1.2 ms on each shape. Four-sum timings cannot isolate register pressure from the unroll change. A separate test accumulated 64 products locally in FP16 and widened each chunk to FP32. Nested inner and outer loops offered no consistent advantage over a periodic widening condition. A matched whole-model run is essential given the observed frequency variation.

A second correctness check used deterministic signed 1/32 operands and biases. For both matrix sizes, every row, every 29th column and the final column matched an integer-scaled CPU dot product with ReLU exactly for the single accumulator and the 32- and 64-element segmented variants. These inputs test indexing and masking. They do not measure roundoff on speech.

The exploratory full-half projection path with FP32 retained in the final main-stack feed-forward sublayer matched the PyTorch reference on 98/98 Chinese and 81/81 Korean frame IDs. The maximum absolute logit errors were 0.103748322 and 0.083632469 respectively. These numbers describe this candidate only. Consult the integration report for the selected execution path and its precision tests.
