# Engineering decisions

* Use dedicated native CPU and Vulkan encoders. The common layer validates SafeTensors, prepares the four conditioning frames and positions, and dispatches complete utterances. Device buffers stay private to each engine. CTC decoding is shared.
* Convert the [official model](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) once. Keep FP32 on disk and optionally pack FP16 with full-precision exceptions. Validate every parameter's name, shape and finite values. No ONNX, Python interpreter, server, CUDA or training library participates in CLI inference.
* Retain the row-major checkpoint. Pack CPU projections into 16-column panels at load time. Intel INT8 uses per-channel scales and per-frame activation quantization. The default precision is FP32.
* Use FP32 normalization, residual accumulation and softmax even in FP16 mode. Some reference activations approach the finite FP16 range. Device argmax avoids transferring full logits for every segment.
* Load Vulkan dynamically and prefer discrete then integrated physical GPUs. A CPU-only installation can start without a Vulkan loader. The FP16 and integer dot-product paths require explicit device capabilities.
* Keep unwinding enabled for fallible bindings and panic containment. Use normal linker garbage collection and strip release symbols. Cargo uses checked-in SPIR-V, with no shader compiler dependency.
* The original svbench directory was absent. Benchmark the public k2-fsa SenseVoice INT8 checkpoint in a separate process. Avoid redistribution of audio and weights.

## Attribution

SenseVKoice source is licensed under [GPL-3.0-only](../LICENSE). Upstream [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) and [FunASR](https://github.com/modelscope/FunASR) source are MIT. [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) is Apache-2.0 and used for comparison only. See individual dependencies for their terms.

SenseVoiceSmall by FunAudioLLM / Alibaba Group is governed separately by the [FunASR model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) referenced by its model card. Preserve the model name, author and source attribution when using or distributing derivatives. Review the upstream terms before use. No upstream checkpoint, derivative weights or speech clips are included in Git.

## Intel INT8 投影保持显式启用

选用 GPU 逐输出通道权重打包与逐帧动态激活量化。CTC 保留填充列并在归约时排除。保留早期层、注意力异常层和 TP 过渡层的浮点路径。筛选数据有限，无法推断其他语料上的准确率，策略和实测见[第四轮](performance/ROUND4.md)。
