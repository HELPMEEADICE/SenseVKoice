# NVIDIA FP16 双缓冲投影和注意力优化

2026-12-16，Windows x86-64，Core i9-14900HX，RTX 5080 Laptop GPU，驱动 621.47。使用相同的打包模型、Vulkan FP16、中文 PCM16 音频和常驻 CTC。基线为[第五轮](ROUND5.md)的 Release CLI（d94c1b5，SHA-256 前缀 `2029e4900ba6`），新版前缀 `39a2b702c9c6`。

## 5 秒音频

[交替测试](nvidia/paired6-5.jsonl)按 AB、BA 顺序交替启动 6 对进程。各进程先执行首次推理，再预热 5 次、测量 30 次。下表合并每版的 180 个推理样本，按最近秩计算分位数。计时包括 GPU 同步和帧 ID 回读，不含预处理、解码和模型加载。

| 版本 | P50 ms | P95 ms | P99 ms | 最大 ms | 低于 20 ms |
|---|---:|---:|---:|---:|---:|
| 第五轮 | 22.33 | 23.38 | 23.91 | 24.44 | 0/180 |
| 本轮 | 18.92 | 19.85 | 20.38 | 21.11 | 174/180 |

每对分别计算 P50 降幅后取中位数为 15.33%。新版 6 个进程的推理 P50 均低于 20 ms，P95 有 5 个低于 20 ms。含预处理和解码的端到端 P50 按进程取中位数从 23.75 ms 降至 20.51 ms。未固定 GPU 频率或清空驱动缓存。新版第一对首次推理为 367.99 ms，其余五对为 39.81–41.17 ms，不能用热推理数据估算冷启动。

[另一次单进程连续 200 次](nvidia/sustain6.json)中，196 次低于 20 ms，P50 为 18.65 ms，P95 为 19.25 ms，最慢为 21.00 ms。所有计时组均未出现 token 漂移或后端回退。

[10 秒](nvidia/paired6-10.jsonl)和[35 秒](nvidia/paired6-long.jsonl)各补测两对，每进程分别测量 30 和 10 次。两种时长均在每对中更快，但跨进程波动较大。10 秒新版 P50 分别为 15.86、23.38 ms，旧版为 31.73、31.70 ms。35 秒新版为 89.13、66.81 ms，旧版为 105.60、105.82 ms。

## 实现与精度

- [投影](../../crates/sensevkoice-model/src/fast/nv_gemm.rs)在两组共享内存之间交替，预取下一块后按原顺序执行 FP32 FMA。每个 K 分块仅同步一次。512 列投影需 18 KiB，1536 或 2048 列投影需 10 KiB。不满足容量要求、首层 560 维输入、特殊 FP32 层和 CTC 沿用原内核。
- [QK](../../crates/sensevkoice-model/src/fast/qk_nv.wgsl)采用带填充的 FP16 共享数组，计算前提升至 FP32。共享内存由 16384 字节降至 8448 字节。[AV](../../crates/sensevkoice-model/src/fast/av_nv.wgsl)一次读取 8 行 V，按原顺序累加，末尾不足 8 行逐行计算。
- GPU 单测对照旧投影内核，覆盖四种投影尺寸和不完整的末尾分块。注意力对照通用实现，覆盖 1、17、87、129、257 帧。两项测试均逐元素相等。
- 中、英、日、韩、粤官方样本分别使用自动及指定语言，另加 35 秒自动模式。11 组的 token、文本、语言、情绪和事件与第五轮一致。中文和韩文各 212 个张量的误差统计与第五轮逐行相同，参考帧预测分别匹配 98/98、81/81。未评估大规模语料的字错率。

## 复现

保留第五轮 CLI 为 `scratch/before6.exe`，输出使用新文件名。

~~~sh
cargo build --release -p sensevkoice-cli
cargo test --release -p sensevkoice-model --lib nvidia_ -- --ignored --test-threads=1
python tools/bench/paired.py scratch/before6.exe target/release/sensevkoice.exe scratch/nv6-check.jsonl --input scratch/5.wav --pairs 6 --verify
target/release/sensevkoice.exe benchmark --backend vulkan --device NVIDIA --precision fp16 --input scratch/5.wav --warmup 5 --iterations 200 --json
~~~
