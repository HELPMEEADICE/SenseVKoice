# Vulkan startup and the mixed-precision checkpoint

## Prepare once

Run from the repository root with the original v1 conversion present. This tool uses Python 3.11 or later only during model preparation.

~~~sh
python -m pip install numpy safetensors
python tools/pack/pack.py models/sensevoice-small
python -m unittest discover -s tools/pack
~~~

The packed file lives beside the original checkpoint. The tool validates the source hash and layout, writes a temporary file, reopens it, checks every tensor, then atomically replaces the destination. A failed check leaves any prior pack in place. Treat both checkpoints as model derivatives covered by the [upstream terms](../DECISIONS.md).

| Filename | Bytes | SHA-256 observed on Windows |
|---|---:|---|
| model.safetensors | 936100028 | eac95ea42c70c90b477838daa814ba7db01581eab3fffcb1c7cc610ec4202269 |
| model.fp16.safetensors | 472608398 | 9cf9ecfc3158754a67ca18bd893506e61845056fb472596b0d8341eb8eaeb6dc |

Packed size is 50.49% of the original. Layout metadata is `sensevkoice-v1-fp16`. All 917 names and shapes remain unchanged. 289 tensors keep FP32, including the embedding, all normalization parameters and the final main-encoder feed-forward pair at `encoder.encoders.48.feed_forward`. This exception addresses the [Korean overflow regression](../ACCURACY.md). The other 628 tensors use IEEE binary16. For the listed checkpoint, a separate PyTorch check found exact equality in all 917 tensors after casting the source to each target dtype. This checks the weights only. Recheck model outputs whenever a kernel or precision policy changes.

## Runtime

Burn 0.22 exposes the WGPU setup returned by `init_with_setup`. The backend now retains that setup alongside the Burn handle so custom pipelines can use the same verified logical device and queue. The setup is reused within a process. All GPU measurements should distinguish model load, first execution and repeated execution.

The original path has several distinct startup costs. FP16 model preparation formerly began from the full FP32 checkpoint. A packed loader can skip the runtime cast and read 463,491,630 fewer bytes. The byte savings alone do not predict elapsed time. CubeCL 0.11.4 has a Vulkan SPIR-V compilation store and an in-memory pipeline cache, while its WGPU descriptor in `src/backend/base.rs` specifies `cache: None`. These differ from an application-managed persistent Vulkan pipeline cache. No driver cache purge was performed.

See the [operator profile](PROFILE.md) for the per-operation timings. Synchronizing each operator inflates them, especially for short GPU workloads. Use the end-to-end runs for latency comparisons.
