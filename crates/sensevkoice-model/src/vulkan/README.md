# Vulkan kernel development

The CLI loads the system Vulkan loader at runtime. Cargo embeds the committed
`spv/*.spv` modules directly. Each model reuses its compute pipelines by
shader and specialization across recordings.

## NVIDIA startup

The recognizer opens Vulkan while a scoped reader validates and pads the
large CTC weight. A fallback to FP32 discards the speculative FP16 read
and uses the full checkpoint. The CTC upload runs first, releasing that
CPU buffer before the layer loop. On NVIDIA's optimized path two alternating
32 MiB regions of the original staging allocation overlap uploads with
reading and validating the next weights. Transfers spanning both regions
use the full arena synchronously. The last batch completes before inference.

On supported NVIDIA devices a cache miss starts two to six scoped compiler
threads, depending on CPU availability. Workers share the driver's internally
synchronized Vulkan pipeline cache. Common kernels take priority. With at
least four workers, spare capacity during upload can cover additional tile
sizes and attention buckets. No worker takes an optional job after it sees
upload completion. All workers join before model creation returns. At the
first input, missing FP32 wide projections can compile alongside attention.
With a restored driver cache, pipelines are created on demand.

When the recognizer is released, the runtime saves changed driver cache
data under `sensevkoice/vulkan` in `%LOCALAPPDATA%` on Windows or
`$XDG_CACHE_HOME` (default `~/.cache`) elsewhere. Files are separated by
device, driver version, architecture and precision. Each file contains
opaque driver output and a checksum. The application never writes audio,
checkpoint tensors or transcripts to these files. It checks size, checksum,
header version, device identity and pipeline cache UUID before reuse.
The checksum detects accidental corruption. Use only a trusted, private
directory. Invalid or inaccessible files are treated as misses. Deleting
the cache while the app is closed is safe.

An absolute `SVK_PIPELINE_CACHE_DIR` replaces the full directory path.
Set it to `off` to disable disk caching. `SVK_PORTABLE=1` skips both the
NVIDIA cache and its startup workers. The Vulkan driver may maintain
its own independent cache.

## Intel request gaps

On an integrated Intel device using the FP16 subgroup path, set
`SVK_INTEL_KEEP_ALIVE_MS` before model creation to request a bounded
activity window. Use `350` for requests that typically arrive after a
300 ms gap. Values outside 11 through 1000 milliseconds, an unset variable
or invalid text disable it. Portable kernels, wide accumulation, FP32,
discrete devices and CPU sessions skip this feature.

After a successful ID prediction, a worker waits roughly 10 ms between
attempts to clear a private 2 MiB device buffer. Timer granularity and
GPU load affect the actual interval. Each clear uses the existing queue
and fence under the same model lock as inference. The worker skips busy
sessions and stops submitting when the window expires. It sleeps until
the next prediction and exits when the model is dropped. No activity is
scheduled on model load alone. No audio or model tensors enter the transfer.

This consumes additional power and GPU time during request gaps. Use it
only for latency-sensitive resident sessions after measuring on the target
device. It cannot prevent delays from competing GPU users. The default
keeps the queue idle. The process leaves system power and priority settings
unchanged.

## Regenerate the offline modules

From the repository root, run the following with Python 3, glslangValidator,
spirv-opt and spirv-val on PATH. The checked-in modules were built with
glslang 16.6.0 and SPIRV-Tools 2026.4 on Windows x86-64.

```sh
python crates/sensevkoice-model/src/vulkan/build.py
git diff --stat -- crates/sensevkoice-model/src/vulkan/spv
cargo build --release --locked
```

The script validates each optimized module against its target Vulkan
environment. Compiler versions can change the resulting bytes. Commit source
and module changes together. A normal release build requires none of these
shader tools.

Set `SVK_PORTABLE=1` before opening the GPU to exercise the portable FP32
or mixed FP16 shaders on Intel or NVIDIA hardware. This skips vendor-specific
tiles and subgroup kernels, so the Intel INT8 option is unavailable. Unset
the variable to restore normal dispatch.

On NVIDIA, `SVK_DISABLE_COOP=1` selects the earlier FMA projections while
keeping the NVIDIA attention kernels. Set it before opening the GPU when
comparing uncollapsed FP16 frame IDs. Cooperative multiply-add can change
rounding even with FP32 accumulators.

## Data and synchronization

* Checkpoint projection weights are contiguous K by N. Specialization IDs
  0 and 1 hold K/4 and N/4, and ID 2 selects bias only, bias plus ReLU, or
  rounded output plus FP32 residual. The CTC head pads to 25,056 columns.
  Both diagnostic logits and GPU argmax exclude the last column.
* The common push constant range holds three 32-bit words. Most kernels
  consume the frame count in the first word. Normalization and activation
  quantization use the second for the number of vectors in each row.
  Weight packing uses K, N/4 and the source offset in half-vector units.
* The portable GEMM uses two shared tiles and FP32 accumulators. NVIDIA
  narrow projections can use eight output rows with 18 KiB of shared
  memory. Intel uses subgroup broadcasts for attention and projections.
  The FP16 expansion projection interleaves two sums. FFN layer 49 always
  uses FP32. INT8 projection weights use per-column scales and 64-channel
  panels except at the padded CTC width. Activation scales are per frame.
* The Intel FP32 FFN passes channel-major groups of four scalars to
  contraction. Unquantized Intel FP16 expansion with subgroup FP16 reuses
  each pair of weights over sixteen frames via two sets of eight
  broadcasts. It writes one or two eight-frame tiles with zero-padded
  tails. Each 16-bit mask holds two activity bits. Two masks occupy the
  same space as a four-channel FP32 activity word. Two vector loads
  supply eight frames for each active channel. Intel FP32
  normalization and attention also write channel-major inputs for the
  512-wide projections. The first QKV, CTC and mixed-precision layer 49
  FFN retain their row-major inputs. Expansion records activity over
  each tile of eight frames, reusing
  the attention context after FSMN. Contraction traverses active channels
  in order. Zero weights are allowed and the loader rejects nonfinite
  weights. The sparse FP16 path keeps the rounded contraction output
  in the attention buffer. Where the next layer reads the same residual,
  its first normalization kernel adds this output in FP32 and writes the
  updated residual in place. The default 70-layer model saves 68 dispatches.
  The last layer of each encoder stage keeps a separate addition.
  Through 192 frames Intel softmax uses one of six register counts,
  rounded up to the next multiple of four scores per lane.
* Intel compact FP16 projections transpose Q and K within each complete
  eight-frame tile. Each head occupies a contiguous range of 256 vectors.
  Incomplete tiles, V, quantized outputs and the wide fallback keep their
  original layout. The QK dispatch receives the layout in the third
  push constant, so AV and FSMN can keep reading V as before.
* NVIDIA FP32 QKV and expansion use 128 columns for 512-wide inputs
  above 32 frames with at least 36 KiB of shared memory. The tile has
  16 rows through 112 frames and 32 rows for longer utterances. Keep
  the original 64-column kernel for the first 560-wide projection.
* NVIDIA FP32 contraction uses a 256-thread prefix scan on devices with
  32-lane subgroups and sufficient workgroup capacity. Each pair of
  frames reuses QKV storage for a count and an ordered list of nonzero
  channels. Only exact zeros are discarded. The last odd frame writes
  one row. The dense projection is the fallback.
* NVIDIA FP16 projections with at least 16 frames can use
  `VK_KHR_cooperative_matrix`. The backend checks Vulkan 1.3, the memory
  model, fixed 32-lane compute subgroups and the 16×8×16 FP16 to FP32
  operation before enabling it. On these devices `nv_pack` transposes
  16×8 half fragments from the staging buffer directly into eight-column
  K panels. Each cooperative load reads 128 consecutive half values.
  Below 16 frames `nv_panel` uses the same weights with scalar FP32 FMAs
  in K order. FP32 and devices without this extension keep the original
  layout. One cooperative subgroup produces 16×16 or 16×32.
  The last partial group loads the last 16 real frames and masks stores
  already owned by the preceding group. Keep every lane active for the
  matrix operations and barriers.
* The general FP32 modules target Vulkan 1.1. Intel subgroup projections
  require negotiated Vulkan 1.2 and at least eight lanes supporting ballot,
  shuffle and arithmetic operations. INT8 additionally requires Vulkan 1.3
  signed dot support and a minimum subgroup width of eight. Intel
  uses eight-lane normalization for 512-column encoder rows. NVIDIA
  uses 32 lanes on warp-sized subgroups. Keep the reduction tree stable,
  since rounding changes can alter subsequent INT8 scales.
* A 64 MiB coherent staging buffer feeds device-local weights. During
  upload, buffers up to 8 MiB can share 16 MiB allocations. Each buffer
  retains its own handle and descriptor range. First-fit placement checks
  alignment, memory type and dedicated allocation requirements. Destroy
  buffers in reverse order so the first buffer releases its block last.
  The staging allocation retires after the upload fence. Each inference uses one compute
  queue submission and one completion fence. The graph uses pipeline barriers
  between dependent dispatches. No cross-queue handoff is involved.
* Up to 16 frame lengths share the largest normal recording's allocations.
  A minimum capacity of 176 frames covers all partials in a 10 s stream.
  A miss at capacity re-records the least recently used command buffer
  and rewrites only its descriptor sets after the preceding fence.
  Growing the arena invalidates all recordings, as do diagnostics.
  Every recording must allocate the same buffers in the same order. Each
  descriptor uses the logical size of its own recording. Changing this order
  requires revisiting `Runtime::alloc` and the cache invalidation tests.
* Diagnostics and timestamp replay use separate recordings. Trace callbacks
  run after the model mutex is released. Timestamp values are milliseconds
  summed by operation. Use ordinary inference for end-to-end benchmarks.

## Validate on hardware

Set the Vulkan index to a device reported by `sensevkoice devices`. The
Khronos validation layer must be installed or its manifest directory must be
on `VK_LAYER_PATH`. The model test requires a real FP32 checkpoint directory
and a little-endian FP32 array of normalized 560-wide feature rows.

```powershell
$env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
$env:VK_LAYER_VALIDATE_SYNC = "1"
$env:SVK_TEST_GPU = "0"
$env:SVK_TEST_MODEL_DIR = (Resolve-Path models/sensevoice-small).Path
$env:SVK_TEST_CMVN = (Resolve-Path scratch/audio/cmvn.f32).Path
cargo test --release -p sensevkoice-model vulkan:: -- --ignored --nocapture --test-threads=1
```

The full command assumes both vendors are available. The Intel signed
projection, interleaving, sparse FFN, fused normalization and local softmax
tests select Intel by name. The optimized attention and cooperative
projection tests select NVIDIA by name. Filter out unavailable hardware
tests with `--skip`. Only the general tests follow `SVK_TEST_GPU`.

Inspect the layer output even when Rust assertions pass. The hardware tests
cover partial projection tiles, padding, nonfinite scores, FSMN boundaries,
CPU versus GPU FP32 captures, nested prediction during trace callbacks,
recording replacement and timestamp replay. Trace output columns are tensor
name, maximum absolute error, mean absolute error, relative L1 and cosine.
Use the separate PyTorch and original-engine regressions to verify each
precision path independently. Disable validation before collecting timings.
