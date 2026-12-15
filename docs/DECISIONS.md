# Engineering decisions

* Use the stable Burn 0.22.0 release with CubeCL 0.11 and WGPU 30.0.2. Cargo.lock pins transitives. Burn 0.22 routes Tensor<D> by runtime Device. The CPU and reference Vulkan implementations share one Burn graph. The optimized Vulkan path uses the same logical layers with specialized WGSL on the Burn queue. Flex has SIMD and Rayon enabled directly, since the minimal Burn feature set otherwise omits both.
* Convert the [official model](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) once. Keep FP32 on disk and optionally pack FP16 with full-precision exceptions. Validate every parameter's name, shape and finite values. No ONNX, Python interpreter, server, CUDA or training library participates in CLI inference.
* Keep the original row-major weights. On Intel, prefer subgroup broadcasting where supported. The [layout experiment](performance/PACK3.md) found no benefit from a second weight format. Keep a wide-accumulation option for accuracy-sensitive callers.
* Use FP32 normalization, residual accumulation and softmax even in FP16 mode. Some reference activations approach the finite FP16 range. Device argmax avoids transferring full logits for every segment.
* Force Vulkan and verify the actual adapter at startup. Exclude software adapters from automatic selection. Intel and NVIDIA devices were available. AMD and Linux require separate testing.
* MinGW ld discards linkme sections that pliron uses to register CubeCL types. An isolated test returned zero registrations and failed with MaybeVectorizedType on the first matrix multiplication. Windows GNU binaries use -Wl,--no-gc-sections. Embedders must apply this flag at their final link. This increases executable size.
* The original svbench directory was absent. Benchmark the public k2-fsa SenseVoice INT8 checkpoint in a separate process. Avoid redistribution of audio and weights.

## Attribution

SenseVKoice source is licensed under [GPL-3.0-only](../LICENSE). Upstream [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) and [FunASR](https://github.com/modelscope/FunASR) source are MIT. [Burn](https://github.com/tracel-ai/burn) and [wgpu](https://github.com/gfx-rs/wgpu) provide MIT/Apache-2.0 options. [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) is Apache-2.0 and used for comparison only. See individual dependencies for their terms.

SenseVoiceSmall by FunAudioLLM / Alibaba Group is governed separately by the [FunASR model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) referenced by its model card. Preserve the model name, author and source attribution when using or distributing derivatives. Review the upstream terms before use. No upstream checkpoint, derivative weights or speech clips are included in Git.

## Intel INT8 投影保持显式启用

选用 GPU 逐输出通道权重打包与逐帧动态激活量化。CTC 保留填充列并在归约时排除。保留早期层、注意力异常层和 TP 过渡层的浮点路径。筛选数据有限，无法推断其他语料上的准确率，策略和实测见[第四轮](performance/ROUND4.md)。
