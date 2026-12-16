# NVIDIA Vulkan FP16 推理优化

2026-12-16，Windows x86-64，RTX 5080 Laptop GPU，驱动 621.47。基线是[第四轮](ROUND4.md)最终发布文件，SHA-256 前缀为 `35dc141997e7`。使用同一份打包权重和中文 PCM16 音频。以下数据仅代表这台笔记本的本轮测试。

## 实测

新版 CLI 的 SHA-256 前缀为 `2029e4900ba6`。每对测试使用两个独立进程，按 AB、BA 交替顺序运行。5 秒、10 秒分别运行 4 对，每个进程首次推理后预热 5 次、测量 30 次。35 秒补测 2 对，预热 2 次、测量 10 次，样本较少，P95 等于该进程最大值。

时间单位为 ms。表中延迟为各进程分位数的中位数，降幅取每对降幅的中位数，因此与直接用表中数值计算的比例略有不同。推理包含 GPU 同步和帧 ID 回读，端到端还包含预处理与解码。

| 输入与原始数据 | 推理 P50 旧 → 新 | 配对降幅 | 推理 P95 旧 → 新 | 端到端 P50 旧 → 新 |
|---|---:|---:|---:|---:|
| [5 秒](nvidia/nvpaired5.jsonl) | 30.54 → 21.98 | 26.27% | 32.28 → 22.98 | 32.06 → 23.38 |
| [10 秒](nvidia/nvpaired10.jsonl) | 36.46 → 31.51 | 13.46% | 37.98 → 32.49 | 39.15 → 34.87 |
| [35 秒](nvidia/nvpaired35.jsonl) | 124.67 → 107.21 | 14.01% | 127.12 → 111.08 | 133.45 → 116.57 |

所有 10 对中，新版推理 P50 和 P95 均较低。未清除驱动缓存或固定 GPU 频率，不宜跨轮次比较绝对耗时。首轮有波动，例如 10 秒第一对中首次推理由 53.21 ms 增至 78.80 ms。以上结论只针对热推理。

## 一致性

- 所有计时进程均使用 NVIDIA Vulkan FP16，无回退，测量期间 token 未变化。中、英、日、韩、粤官方样本分别采用自动和指定语言，另加 35 秒自动模式，11 组新旧输出的 token、转写、语言、情绪和事件一致。
- 对照参考张量，中文 98/98 帧、韩文 81/81 帧的诊断和常驻路径均匹配。每段 212 个张量的 CSV 统计与第四轮的[中文](mixed/validation/r4-nv-zh.csv)和[韩文](mixed/validation/r4-nv-ko.csv)逐行一致。最低余弦相似度分别为 0.9999972951 和 0.9999985525。
- NVIDIA GPU 单测在 1、17、87、129、257 帧下验证优化注意力和通用实现输出的每个 FP16 元素相等。样本验证不能代替大规模语料的识别准确率评估。


## 实现

- [投影](../../crates/sensevkoice-model/src/intel/matmul.rs)保留 64 列输出和 FP32 累加。注意力输出和 FFN 降维的输出宽度只有 512，改用 8 行、K 步长 32 的分块。87 帧时工作组从 48 增至 88。QKV、FFN 升维、CTC 和 FP32 投影保留原分块。
- [QK](../../crates/sensevkoice-model/src/fast/qk_nv.wgsl)每组暂存 16 个查询和 16 个键，复用 16 KiB 工作组内存。边缘线程先参与加载和同步，再跳过无效输出。
- [Softmax 与 AV](../../crates/sensevkoice-model/src/fast/av_nv.wgsl)由同一个 32 线程子组处理一行。归一化权重留在工作组内存，70 层共减少 70 次调度。临时数组容量按帧数向上取 2 的幂，最小为 128。
- [LayerNorm](../../crates/sensevkoice-model/src/fast/norm_nv.wgsl)在一个子组内归约 512 维输入。两种归约均沿用原 FP32 加法顺序。首层 560 维输入和特殊 FP32 层继续走通用实现。

[调度逻辑](../../crates/sensevkoice-model/src/fast/mod.rs)仅为 NVIDIA FP16 启用这些优化。融合和归一化要求设备启用子组且最小、最大子组大小均为 32。QK 单独检查工作组内存容量。无需设置环境变量。

## 复现

在仓库根目录准备打包权重、5 秒和 10 秒样本，将基线另存为 `scratch/before.exe`。每次测试使用新的 JSONL 文件名。

~~~sh
cargo build --release -p sensevkoice-cli
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/nv5.jsonl --input scratch/5.wav --pairs 4 --verify
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/nv10.jsonl --input scratch/10.wav --pairs 4 --verify
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/nv35.jsonl --input scratch/long.wav --pairs 2 --warmup 2 --iterations 10 --verify
cargo test --release -p sensevkoice-model --lib nvidia_attention_matches_generic -- --ignored
~~~
