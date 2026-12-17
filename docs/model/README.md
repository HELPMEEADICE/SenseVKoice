# SenseVoiceSmall implementation

The Rust model runs one utterance at a time. Load FP32 CPU weights with `Model::load_cpu` or open an adapter with `sensevkoice_backend::open` and pass the selected GPU to `Model::load_vulkan`. The [public recognizer](../../crates/sensevkoice/src/lib.rs) handles configuration, PCM input, segmentation, fallback and decoding.

Use Python 3.11 or later for conversion and reference tests only. Install `torch numpy safetensors sentencepiece` and place the [official checkpoint](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/tree/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7) in the model directory with its SentencePiece file renamed to `bpe.model`.

```sh
python tools/convert/convert.py models/sensevoice-small
```

This validates model.pt by SHA-256 before loading weights, checks the vocabulary length, then writes tokens.txt (piece, space, decimal id) and model.safetensors. The Rust loader validates the SafeTensors metadata and reads one tensor at a time to limit peak host memory. Keep the converted model local and respect the upstream model license.

## Layout v1

Every one of the 917 tensors retains its official key and FP32 storage. Linear matrices are transposed into contiguous [input, output] form. The 11-tap depthwise filters become [11, 512]. Shape checks reject incompatible checkpoints. The layer sequence follows the [official model.py](https://github.com/FunAudioLLM/SenseVoice/blob/d90d898430a82d8bbd683af56f97d69e17eed93c/model.py) and [config.yaml](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/config.yaml).

| Parameter path | Native shape or operation |
|---|---|
| embed.weight | [16,560]. Language auto/zh/en/yue/ja/ko selects 0/3/4/7/11/12. Follow with 1, 2 and ITN on/off 14/15. |
| encoder.encoders0.0 | First block, input 560. The attention projections change width so this block skips the attention residual. |
| encoder.encoders.0–48 | Next 49 blocks, input 512 |
| encoder.after_norm | LayerNorm over 512 |
| encoder.tp_encoders.0–19 | Final 20 blocks, input 512 |
| encoder.tp_norm | LayerNorm over 512 |
| ctc.ctc_lo | [512,25055] plus bias, yielding [T+4,25055] raw logits |

Inputs include four conditioning rows before the CMVN features. Multiply by sqrt(512) and add 280 sine and 280 cosine channels starting at time 1. There are no padded frames within a call, so every attention row is valid.

Each block has pre-normalization (norm1, epsilon 1e-5), self_attn.linear_q_k_v [width,1536], four 128-wide heads and self_attn.linear_out [512,512]. The parallel self_attn.fsmn_block computes the centered channel-wise cross-correlation of V (zero extension by five frames at both ends) plus V. Sum these branches, add the input where dimensions match, then apply norm2, feed_forward.w_1 [512,2048], ReLU, feed_forward.w_2 [2048,512] and the second residual. Linear layers have biases. The FSMN filter has none.

FP16 uses mixed precision. Dense projections (except the layer 49 feed-forward pair), attention matmuls and FSMN use FP16 tensors, while positional encoding, normalization, softmax and residual additions use FP32. For example, the reference layer 49 output on the Chinese example reached 63027.84, close to the FP16 finite limit. Forward returns FP32 logits to the caller. Vulkan prediction returns one ID per frame. The argmax kernel encodes nonfinite logits as an invalid ID, which causes prediction to fail.

## Numerical checks

Use a trusted copy of the pinned upstream source. The exporter checks its hash before executing the encoder definitions, removing only the FunASR registry decorator. It loads all encoder weights strictly, adds auto and with-ITN conditioning and applies the original CTC projection. Both programs read the same headerless little-endian FP32 [T,560] CMVN file.

```sh
curl -fL https://raw.githubusercontent.com/FunAudioLLM/SenseVoice/d90d898430a82d8bbd683af56f97d69e17eed93c/model.py -o scratch/model.py
python -X utf8 tools/reference/export.py scratch/model.py models/sensevoice-small scratch/audio/cmvn.f32 scratch/reference
cargo run --release -p sensevkoice-model --example compare -- models/sensevoice-small scratch/audio/cmvn.f32 scratch/reference
cargo run --release -p sensevkoice-model --example compare -- models/sensevoice-small scratch/audio/cmvn.f32 scratch/reference 0 fp16
```

Omit both trailing options for FP32 CPU. Give only the GPU index for FP32. Check stderr for the actual precision. Trace comparisons explicitly read every tensor, so do not use these runs for benchmarking. The CSV contains maximum and mean absolute error, relative L1 (sum absolute error divided by sum absolute reference) and cosine similarity for positional output, each projected attention branch, FSMN branch, block result, final normalization and logits. Both traced logits and the untraced prediction must produce exactly the reference collapsed CTC token sequence. A separate diagnostic checks every tensor cosine against 0.9999 for FP32 or 0.99 for mixed FP16. These initial gates correspond to approximately 1.4% and 14% L2 distance between unit-normalized tensors, allowing more accumulated rounding in half precision over 70 blocks. These tests measure agreement on the chosen input. CER and WER need transcriptions from independent human annotation.

On GNU Windows, MinGW section garbage collection can remove the distributed registrations used by pliron in CubeCL. The example build script keeps these sections. Consumers linking their own final executable with this toolchain should also pass `-C link-arg=-Wl,--no-gc-sections` on the final Rust link step.
