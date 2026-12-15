# Measuring the 65 ms target

The benchmark performs one first inference, five warmups and thirty measured iterations by default. The first call and warmups are excluded from the series. The CLI reserves its sampling vectors before the loop, records four scalar times per invocation and computes summary statistics after the loop. All four arrays in `samples_ms` retain measurement order. Index 0 corresponds to measured iteration 1. The `inference` and `total` summaries preserve nearest-rank percentiles and add the maximum and P95 minus P50.

~~~powershell
target/release/sensevkoice benchmark --backend vulkan --device Intel --precision fp16 --input scratch/5.wav --warmup 5 --iterations 30 --json > scratch/tail-run.json
python tools/bench/tails.py scratch/tail-run.json
python tools/bench/tails.py --stage total --target 65 scratch/tail-run.json
python tools/bench/tails.py docs/performance/resident/r3intel.jsonl
~~~

The script accepts single-run JSON, arrays from `--all-devices` and JSONL from paired.py and crossover.py. It verifies the reported percentiles against all new samples. For historic or Sherpa summaries without a series, unsupported metrics are null. With fewer than 100 iterations the nearest-rank P99 is the maximum.

* `under_target` counts samples strictly below the target. A sample exactly at 65 ms misses a 65 ms target.
* `max_miss_streak` measures consecutive misses. `slowest_iteration` is the first one-based index of a maximum, with corresponding stage timings.
* `mad_ms` measures median absolute deviation around the conventional median. It describes the center and can remain small despite isolated stalls.
* P95 is sample 29 of the 30 sorted values. A P95 below the target can conceal one miss. Report each process separately, check for token changes and report the number of misses. A passing process cannot establish a universal latency bound.

## What the baseline shows

The [Intel five-second run](resident/results/gpu0-fp16-5.json) recorded inference P50 86.24 ms, P95 101.05 ms and maximum 135.20 ms. The end-to-end mean exceeded mean inference by 1.35 ms. The [separate synchronized profile](resident/profile/pr3-0-fp16.csv) averaged 0.74 ms in conditioning and 89.32 ms in the resident encoder and output head combined with dispatch and synchronization. That profile does not isolate driver scheduling or GPU execution. Subtracting P95 values from two stages cannot identify which stage stalled. Inspect the same ordered sample across all stages instead.

At a fixed input length the model already reuses weights, pipelines, bind groups and scratch buffers. Normal prediction submits the complete graph once and waits for the frame IDs. A switch of sequence length or trace mode can force plan rebuilding. Use a separate variable-length test to study that cost. Caching position coefficients can reduce host-side conditioning work. The measured host cost alone cannot account for the gap from 86 to 65 ms. When multiple recognizers share one queue, waiting for the submitted index can avoid depending on later unrelated submissions. Assess that change in a separate concurrent test.

For comparisons alternate A/B, B/A, A/B in fresh processes, retain all measured iterations and use the same input and timing boundary. During measurement avoid overlapping benchmark workloads. Keep machine power and scheduling settings unchanged. Report observed contention alongside the data, and avoid inferring causes from latency alone.
