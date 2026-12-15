# Intel weight layout and cooperative matrix experiment

Windows, 2026-12-16. Vulkan loader 1.4.357.0, Intel RaptorLake-S Mobile Graphics Controller, driver 101.7095. The full device inventory from `vulkaninfo` showed shaderFloat16 enabled, subgroup size 32, minimum 8 and maximum 32. Neither VK_KHR_cooperative_matrix nor VK_NV_cooperative_matrix was advertised for this adapter. The NVIDIA RTX 5080 Laptop adapter reported both extensions and cooperativeMatrix enabled. Match the physical device section before interpreting extension names. This host cannot run a KHR cooperative matrix experiment on Intel with the installed driver.

## Layout comparison

Tested a WGSL FP16 subgroup projection with 16 threads per workgroup, eight rows per lane, four columns per lane and K step 8. Subgroup broadcasts distribute A. A second version used the identical kernel with B tiled by 64 output channels. For a weight matrix of K rows and N columns, the original vec4 index is `row*(N/4) + j`. The alternate index is `(j/16)*K*16 + row*16 + j%16`. This packs an entire K sweep into one contiguous region per workgroup. A third approach used private loads of A and B without broadcasts or workgroup memory.

Inputs had M = 87, as for the 5 s fixture. K × N were 512 × 2048 and 2048 × 512. Both microbenchmarks included bias and ReLU to isolate shape and layout changes. Constant FP16 inputs of 1/32 allow checking the output of each dispatch variant against K/1024 + 1/32. They cannot detect permutations of equal weights. A separate test of the tiled address layout with FP32 accumulation, signed inputs, signed packed weights and signed biases checked every row and every 29th output column plus the last column against an integer reference.

Each entry below is the median of three batches of 12 dispatches, in ms per dispatch, measured around submission through blocking device poll after command recording. Every variant ran one correctness dispatch before timing. Sample lists are in chronological order from the second process launch per shape. The first sample in each subgroup series includes low initial clocks or other startup effects that were not independently isolated.

| K × N | Subgroup row-major | Subgroup tiled | Private 8 × 4 row-major | Private 8 × 4 tiled |
|---|---|---|---:|---:|
| 512 × 2048 | 0.5899, 0.2600, 0.2647, 0.2576 | 0.5130, 0.2735, 0.2740 | 0.4372 | 0.4330 |
| 2048 × 512 | 0.3574, 0.3000, 0.2903, 0.2920 | 0.3687, 0.3053, 0.2999 | 0.7743 | 0.7702 |

The warmed subgroup results favor the existing row-major format. Contiguous tiles showed a small advantage for private loads, but the subgroup alternative was faster on both shapes. Keep row-major weights and avoid extra conversion, duplicate storage and a second shader layout. The optional mixed-precision checkpoint is independent of this decision. This microbenchmark reuses the same 2 MiB weight buffer. It cannot measure whole-model P95, throughput across 70 different layers, or model accuracy.
