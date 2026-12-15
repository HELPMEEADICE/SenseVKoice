# 显存与主机内存

在 Windows 上通过 [WDDM 采样脚本](../../benches/measure-wddm.ps1) 启动独立进程。使用 5 秒输入，首次运行后预热 1 次再运行 3 次以观察分配。该短运行只用于采样内存。正式性能统计见[基准测试](../BENCHMARK.md)。每约 100 ms 加查询开销读取一次进程 GPU 内存计数器，取各适配器实例中的最大采样值。瞬时峰值可能落在采样间隔内。单位为 MiB。

| 路径 | 专用峰值 | 共享峰值 | Burn 活跃分配 | Burn 保留池 |
|---|---:|---:|---:|---:|
| Intel FP32 | 0.03 | 1193.06 | 892.61 | 1158.59 |
| Intel 混合 FP16 | 0.03 | 526.85 | 450.59 | 493.67 |
| NVIDIA FP32 | 1236.92 | 40.89 | 892.61 | 1158.59 |
| NVIDIA 混合 FP16 | 576.85 | 35.89 | 450.59 | 493.68 |

Intel 核显主要使用共享内存。NVIDIA 混合 FP16 这次专用内存峰值小于 600 MiB，FP32 超出目标。不同输入长度、进程缓存与驱动会改变保留池。Burn 在热推理结束后读出逻辑分配量和保留池，WDDM 包括其他驱动分配，两组数据不能相加。进程工作集单独列在正式表格。未持续测量后台空闲 GPU 使用率。

```powershell
./benches/measure-wddm.ps1 -Executable target/release/sensevkoice.exe -Arguments @('benchmark','--input','scratch/5.wav','--backend','vulkan','--device','1','--precision','fp16','--warmup','1','--iterations','3','--json') -OutputCsv scratch/measurement.csv
```
