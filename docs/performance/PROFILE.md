# Operator profile before kernel changes

Baseline fcc8e5c with the profiling callback added, Windows GNU release, 2026-12-16. The first 5 s of the official Chinese sample produce 83 CMVN frames, or T = 87 with conditioning. All four runs used the original Burn forward pass, automatic language detection and ITN.

Each measurement used one ordinary prediction for the reference, one synchronized warmup and three synchronized predictions. All 87 frame IDs on each pass matched the ordinary path for that device and precision. Each callback calls Burn device.sync() before stopping a host timer. The timer includes host work, dispatch and synchronization. Barriers limit fusion, prevent overlap and can alter GPU clocks. These numbers diagnose slow operations under isolation. Use the unfenced benchmark to compare throughput or to claim a speedup.

## Average cumulative milliseconds per utterance

| Operation | Calls | Intel FP32 | Intel FP16 | RTX 5080 FP32 | RTX 5080 FP16 |
|---|---:|---:|---:|---:|---:|
| embedding | 1 | 0.639 | 0.693 | 0.674 | 0.813 |
| norm1_cast | 70 | 37.042 | 32.840 | 29.664 | 29.442 |
| qkv | 70 | 317.867 | 289.623 | 36.611 | 22.159 |
| split_scale | 70 | 25.982 | 21.181 | 16.840 | 13.940 |
| qk | 70 | 50.913 | 54.122 | 28.526 | 17.519 |
| softmax_cast | 70 | 30.544 | 31.197 | 21.079 | 21.580 |
| av | 70 | 37.750 | 41.250 | 21.785 | 14.987 |
| attention_output | 70 | 118.529 | 123.208 | 38.189 | 21.590 |
| fsmn_unfold | 70 | 21.757 | 19.048 | 15.956 | 11.841 |
| fsmn_reduce | 70 | 46.408 | 42.706 | 16.312 | 15.637 |
| sanm_residual | 70 | 17.287 | 16.135 | 10.620 | 11.167 |
| norm2_cast | 70 | 31.944 | 31.012 | 24.271 | 24.981 |
| ffn_up | 70 | 409.487 | 387.215 | 35.391 | 22.068 |
| relu | 70 | 24.381 | 19.934 | 12.855 | 11.282 |
| ffn_down | 70 | 393.332 | 408.856 | 101.675 | 38.782 |
| ffn_residual | 70 | 22.311 | 18.786 | 16.042 | 14.589 |
| tp_norm_cast | 1 | 0.536 | 0.453 | 0.358 | 0.592 |
| ctc | 1 | 70.270 | 66.182 | 1.565 | 1.294 |
| finite_check | 1 | — | 6.316 | — | 1.350 |
| argmax | 1 | 10.726 | 9.441 | 1.687 | 1.735 |
| readback | 1 | 0.345 | 0.406 | 0.198 | 0.148 |
| Whole fenced pass | 1 | 1668.934 | 1621.357 | 430.840 | 297.928 |

Projection timings include bias addition. Attention output includes the head transpose and reshape. The first norm bucket also includes the post-encoder norm before block 50. FP16 denotes mixed precision, with block 49 feed-forward projections in FP32. The whole pass includes callback bookkeeping. The optional finite check occurs only in mixed precision.

## Findings

The five projection groups consumed 1,309.5 ms of the Intel FP32 pass and 1,275.1 ms in mixed precision, about 79% in either case. Across 210 calls each, the median Intel expansion and contraction took 5.339 and 5.352 ms in FP32, versus 5.525 and 5.824 ms in mixed precision. The extra 6.316 ms finite check is a small part of total latency. Mixed precision did not consistently improve these dense operations. Mean and median order differ because the FP32 runs had a longer tail.

For Intel, prioritize 87×512 by 512×2048 and 87×2048 by 2048×512, then QKV and output projection. The first QKV has width 560 instead of 512. For the RTX 5080, synchronization overhead is large relative to the normal inference time. The contraction remains the largest single fenced bucket. Check any fusion or readback changes with whole-model timing before retaining them.

## Reproduction

Run after preparing the model, official sample and Python reference dependencies. Confirm GPU indices first. The commands reproduce the profile on the checked-out code. Optimizations to that path can change the resulting profile.

~~~sh
python tools/bench/fixtures.py
python tests/audio/reference.py models/sensevoice-small scratch/5.wav scratch/op-audio
cargo build --release --workspace --examples
export SVK_BURN_ONLY=1
target/release/examples/profile models/sensevoice-small scratch/op-audio/cmvn.f32 0 fp32
target/release/examples/profile models/sensevoice-small scratch/op-audio/cmvn.f32 0 fp16
target/release/examples/profile models/sensevoice-small scratch/op-audio/cmvn.f32 1 fp32
target/release/examples/profile models/sensevoice-small scratch/op-audio/cmvn.f32 1 fp16
~~~

The example writes per-operation counts, cumulative means and per-call medians and P95 to stdout. Actual adapter, precision and complete pass times go to stderr.
