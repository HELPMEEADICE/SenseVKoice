# SenseVKoice architecture

The workspace uses Rust 2024 and resolver 3. The public crate is sensevkoice. All other libraries can be used independently within the checkout.

| Crate | Responsibility | Boundary |
|---|---|---|
| sensevkoice-core | Language, Device, Precision, Features, Logits, Decoded | CPU-owned row-major buffers |
| sensevkoice-audio | WAV, downmix, resampling, segmentation, features | mono 16 kHz normalized f32 → [T,560] |
| sensevkoice-backend | Vulkan inventory, verified device binding and precision policy | public index/name → ash device and compute queue |
| sensevkoice-model | SafeTensors, conditioned SANM encoder, CTC | [T,560] → [T+4,25055] or [T+4] IDs |
| sensevkoice-decoder | CTC collapse, SentencePiece strings, tags, merging | frame IDs → Decoded |
| sensevkoice | configuration, cancellation, fallback, metrics | WAV or mono PCM → Transcript |
| sensevkoice-cli | commands, JSON, timing statistics | executable |
| bindings/c, bindings/python | optional UTF-8 JSON APIs | cdylib |

## Execution

The constructor reads CMVN and tokens, selects a physical Vulkan adapter or CPU, loads the transposed checkpoint once and synchronizes initial GPU uploads. The CPU uses native FP32 kernels on a private Rayon pool. Per-recognizer locking serializes model access. Caller threads can decode WAVs independently. A single utterance has no padded frames. The optional padded batch utility exposes a valid-frame mask for future batched inference.

The forward path keeps the 70 blocks on the selected device. It reads back frame argmax IDs before returning, so the inference timer includes GPU completion. Diagnostic traces read entire tensors and introduce extra synchronization. See [model mapping](model/README.md) and [audio parity](audio/README.md).

### Checkpoint and CPU

Model::load_cpu and Model::load_vulkan consume the same 917 tensors. The reader bounds the header, verifies payload length, shapes, dtypes and finite values, and reads one tensor at a time. Keep the FP32 checkpoint for CPU and FP32 GPU. The optional packed checkpoint carries the sensevkoice-v1-fp16 layout tag and preserves the FP32 exceptions. Repack when replacing weights.

Conditioning prepends four rows from the embedding table. Host code applies positional encoding. The first block projects 560 channels to 1536 and omits the input residual. Subsequent blocks use 512 channels. Each block has four heads of width 128, an 11-tap depthwise memory branch and a 2048-channel ReLU FFN. Normalize between the main 50 blocks and the 20 TP blocks, then before CTC. The vocabulary has 25055 entries including blank.

The CPU packs projection weights at load time. Runtime feature detection selects the microkernel. Scalar fallback handles other CPUs. Each recognizer owns a Rayon pool and reuses a workspace across calls. CTC reduces vocabulary slabs to bound temporary storage. The full logits API is intended for diagnostics.

### Vulkan execution

The backend dynamically loads the system Vulkan library. Device selection and creation share one physical-device inventory. FP32 targets Vulkan 1.1, FP16 requires Vulkan 1.2 with half arithmetic and 16-bit storage, and integer dot products use Vulkan 1.3. Hardware capabilities and precision determine which pipelines are created. The model owns buffers, descriptors, pipelines and a single compute queue. Barriers order dependent operations. Up to four frame lengths share scratch buffers while retaining separate command recordings. A fence protects host readback and command buffer reuse. Single-queue execution needs no inter-queue semaphore.

### Shader development

Cargo embeds checked-in SPIR-V. See the [kernel guide](../crates/sensevkoice-model/src/vulkan/README.md) for layouts, compiler versions and synchronization tests. For shader changes, install glslangValidator, spirv-opt and spirv-val and run the following from the repository root. Commit both source and regenerated modules. Tool versions can affect binary output.

```sh
python crates/sensevkoice-model/src/vulkan/build.py
cargo build --release --locked
cargo run --release -p sensevkoice-model --example vulkan_bench
cargo test --release -p sensevkoice --test real -- --ignored --test-threads=1
```

Install the Khronos validation layer and set VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation to check GPU execution. Disable it for timings. Integration tests require local checkpoints, zh.wav and compatible GPUs. See [regression tools](../tools/bench/README.md) for timing, replay and per-layer checks.

## Error model and lifecycle

Fallible calls return anyhow::Result. Invalid WAVs, malformed weights, unsupported sample rates and invalid selections carry context. The default CLI tries a discrete GPU first. Explicit Vulkan selection is strict unless --cpu-fallback is set. The library default permits CPU fallback. A failed GPU load or first segment can switch the session permanently to FP32 CPU and records fallback_reason. An error after a successful segment aborts the call to avoid reporting a mixed-backend transcript. Fatal driver failures, aborts and hung GPU queues are outside Rust unwind recovery. Restart the host after a device reset.

Dropping the recognizer frees its weights. The final device owner destroys its logical device before unloading the instance and library. Cancellation observes an AtomicBool between segments and after inference. It cannot interrupt a GPU dispatch. Long recordings are read into host memory and split near low energy, by default at most 30 seconds each. Results can lose words crossing boundaries. Input files must be WAV with PCM16 or float32 samples.
