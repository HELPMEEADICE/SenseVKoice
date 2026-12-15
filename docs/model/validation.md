# Layer validation on 2026-12-16

The reference used the [pinned upstream encoder](https://github.com/FunAudioLLM/SenseVoice/blob/d90d898430a82d8bbd683af56f97d69e17eed93c/model.py) under PyTorch 2.15.0+cpu FP32 with four threads. It ran on the Chinese example with automatic language detection and ITN. The Windows x86-64 Rust comparison used the workspace's optimized release libraries and the compare example, built by Cargo with MinGW's `--no-gc-sections`. This test fixes the input to isolate network error from resampling and feature extraction.

```sh
python tests/audio/reference.py models/sensevoice-small models/sensevoice-small/zh.wav scratch/audio
```

Follow the [export and comparison instructions](README.md#numerical-checks) on the resulting CMVN features. The exact input used here had shape [94,560] and SHA-256 `540da1d4b8f187f291158779fe2c703541269ddb0a26e35ea11dd7945c97f486`. PyTorch produced logits [98,25055] with SHA-256 `e839589bd2d27616f8e9c16fc32bf41c645badb36329a62cca0b2b35666d6a48`. Small numerical differences can change either digest on other machines.

The first four numeric columns measure raw CTC logits. The last column includes all 212 tensors. Each row links to the complete layer measurements. A cosine displayed as 1.0000000000 is rounded.

| Device and precision | Max absolute | Mean absolute | Relative L1 | Cosine | Minimum cosine |
|---|---:|---:|---:|---:|---:|
| [Flex CPU FP32](cpu-fp32.csv) | 0.000030518 | 0.000002285 | 0.000000348 | 1.0000000000 | 1.0000000000 |
| [Intel Vulkan FP32](intel-fp32.csv) | 0.000028610 | 0.000002349 | 0.000000358 | 1.0000000000 | 1.0000000000 |
| [Intel Vulkan mixed FP16](intel-fp16.csv) | 0.025356293 | 0.002458107 | 0.000374774 | 0.9999999194 | 0.9999979298 |
| [NVIDIA Vulkan FP32](nvidia-fp32.csv) | 0.000030518 | 0.000002138 | 0.000000326 | 1.0000000000 | 1.0000000000 |
| [NVIDIA Vulkan mixed FP16](nvidia-fp16.csv) | 0.022378922 | 0.002326783 | 0.000354752 | 0.9999999244 | 0.9999307699 |
| [Korean · Intel mixed FP16](ko-intel-fp16.csv) | 0.035289764 | 0.004467192 | 0.000445969 | 0.9999999191 | 0.9999983974 |
| [Korean · NVIDIA mixed FP16](ko-nvidia-fp16.csv) | 0.036876678 | 0.004320486 | 0.000431324 | 0.9999999196 | 0.9999984890 |

The first five rows use the Chinese example. All five runs matched all 98 frame IDs for both the traced logits and the normal prediction path. Collapsed CTC tokens matched exactly. The reference transcript was `<|zh|><|NEUTRAL|><|Speech|><|withitn|>开放时间早上9点至下午5点。`.

The final two rows use the official Korean sample, with the same frontend recipe and PyTorch export. Both GPUs matched 81/81 frame IDs in both paths. This sample exposed a half-precision overflow at layer 49. The reference there reached 68,096.40. Keeping that block's feed-forward projections in FP32 resolved the issue. A runtime finite check now rejects invalid FP16 logits before decoding.

These samples are regression tests. No independently labeled corpus was available for CER or WER.
