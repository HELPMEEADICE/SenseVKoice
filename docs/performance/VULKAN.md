# Vulkan execution and measurement

## Selection and lifetime

SenseVKoice requests a Vulkan-only WGPU instance. Public indices are the order of enumerated discrete, integrated and virtual GPUs. The list excludes software CPU adapters and unclassifiable devices. Automatic selection prefers a discrete GPU, then an integrated GPU. A virtual GPU needs an explicit index or a unique case-insensitive substring. Run the devices command again after hardware changes.

Burn 0.22 dispatches tensors by device. The backend maps a public index to the ordinal within its adapter class, calls Device::wgpu_options with Vulkan explicitly selected and verifies the returned adapter against the inventory. The comparison includes name, vendor, device and PCI bus ID when supplied. SHADER_F16 on the adapter, the activated feature on the logical device, and Burn dtype support are all required to honor FP16.

CubeCL registers each selector once. A process-wide cache and per-selector lock prevent double registration and let recognizers share runtime resources. Model weights belong to the recognizer. Restart the process after hardware changes, driver resets or unrecoverable device loss. A host that already initialized the same selector outside this library may encounter a registration error.

## GPU smoke test

Run from the workspace root.

~~~sh
cargo run --release -p sensevkoice-backend --example vulkan_bench
~~~

Each record covers one requested precision and GPU. Two matrices of ones with shapes 88 × 512 and 512 × 2048 exercise a feed-forward projection. Every result is read and checked against 512. Device synchronization occurs before stopping each timer. Readback and verification happen outside the timer. The example records one cold call, five warmups and 30 timed calls. It uses nearest-rank percentiles. Opening the second precision on the same GPU reuses the registered device. First-call latency can include shader compilation and driver cache effects. It cannot isolate shader compilation alone. Use CLI model benchmarks for recognition latency.

## Memory measurements

Burn reports live tensor allocator bytes and reserved pool bytes. Neither measures total physical GPU residency. Pipeline objects, drivers and external allocations can add overhead. On Windows with PowerShell 7, use a fresh process per device and precision. For example, use an existing WAV and a new CSV path.

~~~powershell
./benches/measure-wddm.ps1 -Executable target/release/sensevkoice.exe -Arguments @('benchmark','--backend','vulkan','--device','0','--precision','fp16','--input','sample.wav','--warmup','5','--iterations','30','--json') -OutputCsv mem.csv > run.json
~~~

The CSV records WDDM dedicated, shared and committed bytes by process and adapter instance. Process working set repeats across instances at each sample. Group by instance. The maximum sampled value is a lower bound on peak usage. The process may touch both adapters during enumeration. Intel unified memory can appear as shared usage. WDDM counter updates and CIM queries are slower than individual calls. Use separate runs for timing and monitoring.

## Runtime behavior

The locked cubecl-wgpu 0.11.4 compute server retains compiled pipelines by kernel ID and can use a SPIR-V compilation store when enabled in CubeCL. Its WGPU compute descriptor sets the explicit pipeline cache to None. Persistent driver behavior depends on the machine. Varying sequence lengths may select new kernels. Report shape changes separately, and warm representative lengths before measuring steady state. Blindly padding recognition input can change attention near the end of an utterance.

Burn fusion is enabled. The default CubeCL task batch size is 32. To investigate submission overhead set CUBECL_WGPU_MAX_TASKS to a positive integer in a fresh process and compare synchronized model measurements, memory and token agreement. Avoid reading intermediate tensors during timing.

## Windows GNU linking

The tested MinGW linker discards the pliron interface registrations used by CubeCL unless section garbage collection is disabled. The executable then reports a missing MaybeVectorizedType implementation on the first tensor operation. When embedding this library in a Windows GNU application, configure the **final executable** with the following Cargo target setting, or copy the conditional link argument from the backend build script into the application's build script.

~~~toml
[target.x86_64-pc-windows-gnu]
rustflags = ["-C", "link-arg=-Wl,--no-gc-sections"]
~~~

This affects binary size. Rust library build scripts cannot propagate that linker flag to downstream binaries. No extra flag is intended for Linux or MSVC.

## Local smoke results

Windows x86_64 GNU, Burn 0.22.0, CubeCL 0.11.0, cubecl-wgpu 0.11.4 and WGPU 30.0.2. These diagnostics were collected while unrelated compilation was running. The [raw results](gemm.jsonl) use the Cargo release build with MinGW section GC disabled. They verify GPU execution and arithmetic. For speed comparisons use separate end-to-end measurements on an idle machine.

| Public index / adapter | Vulkan API | Driver | dtype | First ms | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---|---|---|---:|---:|---:|---:|---:|
| 0 Intel RaptorLake-S Mobile integrated | 1.4.323 | 101.7095 | FP32 | 563.12 | 5.594 | 5.551 | 5.769 | 6.082 |
| 0 Intel RaptorLake-S Mobile integrated | 1.4.323 | 101.7095 | FP16 | 533.70 | 5.860 | 5.899 | 6.032 | 6.058 |
| 1 NVIDIA RTX 5080 Laptop discrete | 1.4.357 | 621.47 | FP32 | 216.82 | 0.447 | 0.449 | 0.559 | 0.593 |
| 1 NVIDIA RTX 5080 Laptop discrete | 1.4.357 | 621.47 | FP16 | 263.82 | 0.403 | 0.312 | 0.610 | 0.682 |

All four configurations returned the requested dtype and exact values for every element. Vulkan API versions came from vulkaninfo. Both adapters exposed timestamp queries, subgroups and shader FP16. The full model includes reductions, attention, reshapes, memory convolution and dispatch overhead. Multiplying these single-operation timings by layer count cannot predict its runtime.
