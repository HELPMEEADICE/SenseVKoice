# Intel packed INT8 projections

## Hardware and lowering

On 2026-12-16 the Intel RaptorLake-S Mobile Graphics Controller with driver 101.7095 reported both `shaderIntegerDotProduct = true` and `integerDotProduct4x8BitPackedSignedAccelerated = true` in its own section of `vulkaninfo`. WGPU HAL 30.0.2 Vulkan checks the feature in `src/vulkan/adapter.rs`. Naga 30.0.2 can emit SPIR-V OpSDot for `dot4I8Packed` in `src/back/spv/block.rs`. No instruction-level hardware trace was taken. This path uses packed integer arithmetic and subgroup broadcasts. The adapter does not need cooperative matrices.

## Contract

The [shader generator](../../crates/sensevkoice-model/src/intel/dot8.rs) consumes A[M,K/4] u32 and B[K/4,N] u32 with the first signed byte in the low eight bits. A must be bound at its exact logical size. Each lane computes four columns across four or eight rows. All sixteen invocations participate through the last subgroup broadcast. Invalid rows replicate an input and mask their stores. The workgroup requires subgroups with at least eight active lanes. K is divisible by 8 and N by 4. The integrated packer groups 64 adjacent output columns as one contiguous panel for full tiles. The 25056-wide CTC head stays row-major and masks the last partial tile.

The accumulator is signed i32. Even for K = 2048, the maximum absolute dot product is bounded by 2048 × 128² = 33,554,432. Final dequantization multiplies by the per-row and per-column FP32 scales, adds the FP16 bias in FP32 and optionally applies ReLU. The result is rounded to FP16. Activation quantization and model weight packing are separate from this shader.

## Standalone measurements

Intel Vulkan, M = 87. Each timing is median milliseconds per projection from five submissions of 70 dispatches, cycling through 70 independent weight buffers. The timer covers queue submission through completion by device polling. It excludes pipeline creation, command encoding, activation quantization and weight upload. For comparable workloads, both shapes used bias and ReLU. These isolated results cannot predict whole-model latency. The host was not frequency locked.

| K × N | Rows per lane | Packed words per loop | Trial 1 | Trial 2 |
|---|---:|---:|---:|---:|
| 512 × 2048 | 8 | 2 | 0.1943 | — |
| 512 × 2048 | 8 | 4 | 0.1570 | 0.1594 |
| 512 × 2048 | 8 | 8 | 0.1522 | 0.1509 |
| 2048 × 512 | 8 | 2 | 0.2032 | — |
| 2048 × 512 | 8 | 8 | 0.2013 | 0.2081 |
| 2048 × 512 | 4 | 4 | 0.1869 | 0.1916 |

The narrower FFN output uses four rows per lane with four packed words per iteration. The wider expansion uses eight rows with eight words. Initial QKV with K = 560 uses four words to avoid a partial last iteration.

## Arithmetic verification

The timing harness checked all outputs from a warm dispatch with repeated signed unit bytes, two scales of 1/32, and bias 1/32. A second GPU run used the original row-major shader, nonuniform positive and negative operands, and row and column scales varying from 1/32 through 3/32. It checked all 87 rows, every 29th column and the last column against a CPU integer dot product allowing FP16 output rounding. All checks passed for 560 × 1536, 512 × 1536, 512 × 512, 512 × 2048 and 2048 × 512. ReLU was enabled only for the expansion. These tests check the implementation on quantized inputs. Accuracy relative to floating-point inference requires speech-level tests.
