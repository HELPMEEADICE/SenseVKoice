# SenseVKoice architecture

The workspace uses Rust 2024 and resolver 3. The public crate is sensevkoice. All other libraries can be used independently within the checkout.

| Crate | Responsibility | Boundary |
|---|---|---|
| sensevkoice-core | Language, Device, Precision, Features, Logits, Decoded | CPU-owned row-major buffers |
| sensevkoice-audio | WAV, downmix, resampling, segmentation, features | mono 16 kHz normalized f32 → [T,560] |
| sensevkoice-backend | Vulkan inventory, verified device binding and precision policy | public index/name → Burn device |
| sensevkoice-model | SafeTensors, conditioned SANM encoder, CTC | [T,560] → [T+4,25055] or [T+4] IDs |
| sensevkoice-decoder | CTC collapse, SentencePiece strings, tags, merging | frame IDs → Decoded |
| sensevkoice | configuration, cancellation, fallback, metrics | WAV or mono PCM → Transcript |
| sensevkoice-cli | commands, JSON, timing statistics | executable |
| bindings/c, bindings/python | optional UTF-8 JSON APIs | cdylib |

## Execution

The constructor reads CMVN and tokens, selects a physical Vulkan adapter or CPU, loads the transposed checkpoint once and synchronizes initial GPU uploads. The CPU uses Burn Flex on a private Rayon pool. Per-recognizer locking serializes model access. Caller threads can decode WAVs independently. A single utterance has no padded frames. The optional padded batch utility exposes a valid-frame mask for future batched inference.

The forward path keeps the 70 blocks on the selected device. It reads back frame argmax IDs before returning, so the inference timer includes GPU completion. Diagnostic traces read entire tensors and introduce extra synchronization. See [model mapping](model/README.md) and [audio parity](audio/README.md).

### Vulkan fast path

Model::load_wgpu shares Burn's verified WgpuSetup. The encoder uploads one set of weights and reuses pipelines across lengths. A single cached plan owns exact-size scratch buffers and bind groups. Changing frame count or enabling tracing replaces the plan. No attention padding is introduced. A normal encoder invocation clears the first residual and submits all 70 blocks together. The 2 × 2 QK tile handles odd lengths with masked stores. FP16 storage retains FP32 accumulation, normalization, residuals, softmax and the sensitive final main-stack FFN.

The encoder returns the final [T,512] hidden state through a host staging buffer to a Burn tensor for tp_norm. NVIDIA uses Burn for projection and argmax. Intel stages normalized states to a 25,056-wide tiled CTC head and reduces logits to 98 winners per frame. It excludes the padded class, rejects nonfinite values, passes winner scores back to Burn for argmax and maps groups to token IDs on the host. Diagnostic traces use full logits. Synchronization and these transfers count toward inference time. The program does not assume zero-copy interoperability.

Model::load preserves the generic Burn implementation for CPU and Vulkan comparison. SVK_BURN_ONLY selects it at recognizer creation. The FP16 fast path prefers the optional packed checkpoint. The loader checks layout, shapes, types and finite values. Only the packing tool checks the source hash. See [operator profile](performance/PROFILE.md) and [benchmark](performance/OPTIMIZATION.md).

## Error model and lifecycle

Fallible calls return anyhow::Result. Invalid WAVs, malformed weights, unsupported sample rates and invalid selections carry context. The default CLI tries a discrete GPU first. Explicit Vulkan selection is strict unless --cpu-fallback is set. The library default permits CPU fallback. A failed GPU load or first segment can switch the session permanently to FP32 CPU and records fallback_reason. An error after a successful segment aborts the call to avoid reporting a mixed-backend transcript. Fatal driver failures, aborts and hung GPU queues are outside Rust unwind recovery. Restart the host after a device reset.

Dropping the recognizer frees its weights. The CubeCL runtime can retain allocator pages and pipelines across instances. Cancellation observes an AtomicBool between segments and after inference. It cannot interrupt a GPU dispatch. Long recordings are read into host memory and split near low energy, by default at most 30 seconds each. Results can lose words crossing boundaries. Input files must be WAV with PCM16 or float32 samples.
