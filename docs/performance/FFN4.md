# Intel FP16 projection tuning

Windows, Intel RaptorLake-S Mobile Graphics Controller, 101.7095. The [production shader](../../crates/sensevkoice-model/src/intel/ffn.rs) advances by four packed four-element vectors per iteration. The former two-vector loop advanced by eight scalar elements. K is divisible by 16 for all eligible matrices including the initial 560-wide projection. The new loop preserves the sequence of products and the order of additions within each register. The dual accumulation used before ReLU still alternates in groups of four.

## Isolated measurements

A Vulkan WGPU development harness used 87 rows and 70 distinct weight buffers per shape, rebinding a different buffer for each dispatch in the same compute pass. Activations, output buffer and bias were reused. The harness checked that every output after one dispatch equaled K/1024 + 1/32 for repeated 1/32 inputs, weights and bias. This detects incomplete writes and incorrect loop bounds. It cannot detect permutations or validate speech accuracy. The regular whole-model comparison is required for that.

Each entry below is the median of three durations, measured from submission through a blocking device poll, divided by 70. Encoding, pipeline compilation and initial correctness checks were outside that interval. Six pairs alternated the former kernel (A) with the candidate (B), in order AB, BA, BA, AB, AB, BA. Values are milliseconds per dispatch. Timing includes all six pairs, including the initial cold-clock observation. Workgroup width stayed at 16, with eight rows and four columns per invocation.

| K × N | Scalar K step | Six observations | Median |
|---|---:|---|---:|
| 512 × 2048 | 8 | 0.3163, 0.2801, 0.2782, 0.2737, 0.2791, 0.2833 | 0.27960 |
| 512 × 2048 | 16 | 0.2629, 0.2626, 0.2631, 0.2642, 0.2650, 0.2722 | 0.26365 |
| 2048 × 512 | 8 | 0.3128, 0.3101, 0.3086, 0.3080, 0.3090, 0.3056 | 0.30880 |
| 2048 × 512 | 16 | 0.2683, 0.2702, 0.2705, 0.2689, 0.2687, 0.2677 | 0.26880 |
| 512 × 1536 | 8 | 0.2223, 0.2075, 0.2069, 0.2091, 0.2070, 0.2060 | 0.20725 |
| 512 × 1536 | 16 | 0.2041, 0.1935, 0.1947, 0.2009, 0.1984, 0.1953 | 0.19685 |
| 512 × 512 | 8 | 0.1433, 0.1022, 0.0840, 0.0944, 0.0833, 0.0822 | 0.08920 |
| 512 × 512 | 16 | 0.1160, 0.1010, 0.0715, 0.0712, 0.0707, 0.0715 | 0.07150 |

## Trade-offs

The contraction fell from 0.3088 to 0.2688 ms. Expansion improved by a smaller margin. Keeping the 8 × 4 output footprint and extending the inner loop reduces loop overhead without adding accumulator vectors. Register allocation, occupancy and memory bandwidth were not independently observable in this test.

Preliminary screens included workgroup widths of 16, 32, 64 and 128 and row counts of 4, 6, 8, 10, 11, 12 and 16. On expansion, 16 rows with four columns took 2.3566 ms. Reducing the output vector width to two columns brought 16 rows to 0.3271 ms. The original eight rows and four columns took 0.2791–0.2927 ms in the same sweep. This evidence favors retaining the original output footprint. The sweep does not establish which variants spilled registers. The row-major checkpoint and the activation packing remain unchanged.
