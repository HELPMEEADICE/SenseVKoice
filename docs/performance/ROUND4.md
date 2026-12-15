# Intel 混合 INT8 投影和尾延迟

2026-12-16，Windows x86-64，Core i9-14900HX。[设备清单](mixed/results/devices.json)中的 GPU 0 为 Intel RaptorLake-S Mobile Graphics Controller，驱动 101.7095。GPU 1 为 NVIDIA GeForce RTX 5080 Laptop，驱动 621.47。前版为 2a14ea7，使用上一轮验证过的 Release 文件，SHA-256 以 0d9545be071e 开头。

**没有达到 5 秒稳定低于 65 ms 的目标。** 更激进的 INT8 方案能在短测中低于 65 ms，但改变了多语言 token 或未通过逐层阈值，没有交付该方案。最终实现显式启用混合精度，普通 Intel FP16 保留浮点投影。NVIDIA 沿用原来的投影与注意力路径。

## 原基准与交替测试

采用同一份 16 kHz 单声道 PCM16 中文音频，前 5 秒和重复后截断至 10 秒。各进程单独加载，第一次推理后预热 5 次、正式执行 30 次。推理包含条件输入、整网和同步取回帧 ID。总耗时还含音频和解码。Sherpa 以 decode_stream 为推理边界。分位数使用最近秩，30 次时 P99 等于最大值。所有计时单位为 ms。未重置驱动缓存，首次推理含管线创建等成本，无法独立测量 shader 初始化。对比时未修改系统电源设置、结束其他应用或丢弃离群点。

[完整 16 组数据表](mixed/suite.md)及[原始 JSON](mixed/results)含平均值、P50、P95、P99、加载与首次耗时、实时倍速、RTF、峰值 RSS、设备缓冲区及转写。完整基准按配置依次执行，不能消除桌面负载变化。

| 后端 | 5 秒 P50 | 5 秒 P95 | 10 秒 P50 | 10 秒 P95 |
|---|---:|---:|---:|---:|
| Intel FP16 | 95.92 | 99.28 | 181.19 | 188.62 |
| Intel 混合 INT8 | 78.22 | 81.32 | 157.51 | 160.08 |
| Sherpa CPU INT8 8 线程 | 72.70 | 77.61 | 138.27 | 155.51 |
| RTX 5080 FP16 | 33.38 | 34.55 | 41.80 | 42.91 |

[交替明细](mixed/pairs.md)逐列列出三对新进程的结果，顺序 AB、BA、AB。每组 90 次。表内汇总取三个进程各自统计值的中位数，不能当成合并样本分位数。无原始序列的旧版和 Sherpa 不计算达标次数。交替组均使用 5 秒音频，CPU 对照为 Sherpa-ONNX INT8 8 线程。

- [intel](mixed/r4intel.jsonl) 对比旧版 FP16 与混合 INT8。P50 从 129.40 降至 99.70，P95 从 135.30 降至 105.81。各进程的 P95 减 P50 中位数从 5.90 变为 6.37，绝对尾延迟下降，抖动幅度没有同步改善。
- [cross](mixed/r4cross.jsonl) 中 Sherpa 和混合 INT8 的 P50 分别为 73.50 和 99.19。Intel 最慢一次为 179.18。旧版对照也比上轮慢，Windows GPU 计数器快照显示桌面合成器及其他应用同时有 GPU 活动。未测到 GPU 频率，不能断言具体原因。
- [nv](mixed/r4nv.jsonl) 的 NVIDIA FP16 热 P50 从 18.39 到 18.08，P95 从 18.83 到 18.63。加载中位从 884.81 到 945.43，首次从 35.70 到 39.75。不能宣称冷启动改善。
- 完整基准与首批交替测试后，把前 256 帧位置编码从整体初始化改为按需初始化，增加测试和注释。下方列出最终构建的独立复测，避免混用两次构建。

## 实现与算子测量

三个并行任务分别验证了 [INT8 点积](DOT8.md)、[FFN 寄存器与循环展开](FFN4.md)、[P95 原始序列统计](TAIL4.md)。集成后的实际路径使用 Burn 所在 WGPU Vulkan 设备，整网一次提交，每段仅读回最终帧 ID。5 秒输入为 87 帧，回读 348 字节。诊断模式单独读回张量，不用于性能计时。

- 权重在加载时从 FP16 在 GPU 上按输出通道取绝对峰值，以峰值除以 127 为比例，打包成四个有符号字节。每 64 个输出通道连续存放，CTC 的 25056 列保留行优先布局，屏蔽末尾填充类别。激活按帧对称量化。WGSL dot4I8Packed 以 i32 累加，FP32 反量化和加偏置，结果写回 FP16。实机报告支持加速整数点积，未采集硬件指令追踪。
- 从 0 开始计数，对第 20–39、41–49、60–69 层的 QKV、输出、FFN 升降维以及 CTC 使用 INT8。第 49 层 FFN 仍用 FP32。其余维持混合 FP16。保留第 40 层的依据是注意力张量对上游误差敏感。保留 TP 前十层可降低 FSMN 误差。策略用有限样本筛选，存在过拟合风险。
- 普通 Intel FP16 投影将 K 循环展开到 16，保持累加次序。QK 和 AV 由子组广播复用八个查询。调换工作组遍历次序的实验使全量 INT8 候选的 FFN 降维从约 17 ms 增至约 23 ms，已撤回。另一项单子组 LayerNorm 实验改变了日语和粤语输出，也已撤回。

下表为 5 秒 GPU timestamp 诊断，每列取三次独立重放的中位数，每次累计 70 层。独立计时会引入额外 pass 开销。NVIDIA 记录的单算子计时几乎相同且总和与同步时间差异过大，仅保留原始记录，不据此判断瓶颈。

| Intel | QKV | QK | AV | 输出 | FFN 升维 | FFN 降维 | 激活量化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 14.21 | 5.61 | 2.25 | 5.47 | 18.92 | 19.48 | 0 |
| 混合 INT8 | 12.79 | 4.81 | 2.26 | 4.82 | 15.01 | 18.70 | 2.41 |

FFN 降维仍为最大单项。后续可在额外标注语料上校准激活离群通道，验证 FFN 降维分组缩放和量化融合。需要结合 GPU 频率、内存带宽和调度跟踪解释长尾，当前无法从单次计时判定带宽或寄存器瓶颈。

## 精度和内存

[逐层 CSV、比对日志、多语言结果、算子计时与 WDDM 记录](mixed/validation)。中韩各 212 个张量与官方 PyTorch FP32 对照，沿用原有最低余弦 0.99 及 CTC 合并后 token 完全一致的门槛。下表误差为 logits，最低余弦取所有观测点。

| 混合 INT8 | 最低余弦 | 最大绝对误差 | 平均绝对误差 | 相对 L1 | logits 余弦 | 逐帧一致 |
|---|---:|---:|---:|---:|---:|---:|
| 中文 | 0.995751 | 0.7530 | 0.0782 | 0.01192 | 0.999918 | 98/98 |
| 韩语 | 0.998336 | 2.2874 | 0.1326 | 0.01324 | 0.999816 | 80/81 |

Intel 混合、Intel FP16 和 NVIDIA FP16 的中、英、日、韩、粤官方示例各测自动和指定语言，三组各 10/10 与 Burn CPU 的 token 一致。两种音频长度的全部 Vulkan 配置均与前版对应浮点输出一致，混合模式对照前版 FP16。5 秒截断样本各引擎均转写为“开饭时间早上9点至下午5点。”，完整官方中文样本为“开放时间早上9点至下午5点。”。没有独立标注测试集，不报告 CER 或 WER。

5 秒输入下 WGSL 显式缓冲区由 457.84 降至 331.63 MiB，主测峰值 RSS 从 726.16 降至 618.88 MiB。独立 WDDM 采样使用 1 次预热与 5 次测量，Intel FP16 共享峰值 577.01 MiB，混合模式 450.58 MiB，两者专用均约 0.03 MiB。NVIDIA FP16 专用峰值 572.21 MiB，共享峰值 35.89 MiB。采样可能漏掉瞬时峰值，各口径存在重叠，不相加。

## 复现

在仓库根目录按既有基准准备权重、scratch/5.wav、scratch/10.wav、Sherpa 模型和 Python 验证环境。交替脚本要求新的输出路径和前版独立可执行文件。只在诊断示例中使用 SVK_PROFILE_INT8。

~~~powershell
cargo build --release --workspace --lib --bins --examples
$env:SVK_RESULTS='scratch/repeat'
python tools/bench/suite.py
python tools/bench/paired.py scratch/before4.exe target/release/sensevkoice.exe scratch/intel-check.jsonl --device Intel --intel-int8
python tools/bench/crossover.py target/release/sensevkoice.exe scratch/cpu-check.jsonl --intel-int8
python tools/bench/paired.py scratch/before4.exe target/release/sensevkoice.exe scratch/nvidia-check.jsonl --device NVIDIA
python tools/bench/tails.py scratch/intel-check.jsonl
python tests/multilingual.py --device Intel --intel-int8
$env:SVK_PROFILE_INT8=1
target/release/examples/profile.exe models/sensevoice-small scratch/op-audio/cmvn.f32 0 fp16
target/release/examples/compare.exe models/sensevoice-small scratch/audio/cmvn.f32 scratch/reference 0 fp16
Remove-Item Env:SVK_PROFILE_INT8
~~~

## 最终 Release 复测

最终 CLI SHA-256 为 `35dc141997e790e3d1155e0bdb93eb01bc107712fec4a714cd923a334dc9ec6c`。这三组再次分别交替执行，组间负载变化明显，只在同一组内计算差值。

| 交替对照 | 参考 P50 | 本版 P50 | 参考 P95 | 本版 P95 |
|---|---:|---:|---:|---:|
| [Intel 旧 FP16 与混合 INT8](mixed/r4release.jsonl) | 111.07 | 96.29 | 128.86 | 109.50 |
| [Sherpa 8 线程与 Intel 混合 INT8](mixed/r4recheck.jsonl) | 72.51 | 86.01 | 77.71 | 91.42 |
| [RTX 5080 前后 FP16](mixed/r4rtx.jsonl) | 18.47 | 18.17 | 18.89 | 18.82 |

Intel 对前版 P50 降低 13.3%，P95 降低 15.0%。三组进程各自的 P95 减 P50 中位数从 21.52 降至 13.20。第一对中旧版 P50 为 89.00，新版为 104.05，新版更慢。两组最终 Intel 测试合计 180 次，无一次低于 65 ms。与 Sherpa 直接交替时 P50 慢 13.50 ms。NVIDIA 加载中位由 909.84 到 920.97，首次推理由 36.71 到 37.05，热推理没有明显退化。

另筛查了 17 种扩大覆盖范围的方案，包括对前 20 层或 TP 过渡区分别增加 FFN 升维、降维、QKV 或输出投影量化。每个方案在 13 项回归中均出现至少一项 token 差异。该组回归包括五语种自动和指定语言、5 秒、10 秒及长音频。未将这些候选合入。
