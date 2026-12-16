# 第七轮 · NVIDIA 端到端延迟

2026-12-16，Windows x86-64，Core i9-14900HX，RTX 5080 Laptop GPU，驱动 621.47。旧版为[第六轮](ROUND6.md)提交 a3427d7，Release CLI SHA-256 前缀 `39a2b702c9c6`，新版为 `5b6ec7dd4942`。使用同一打包模型、Vulkan FP16、4 个 CPU 工作线程和相同的中文 PCM16 文件。每次转写重新读取音频，包含预处理、模型推理、等待 GPU 回读、解码和合并。模型加载与首次推理单独计时。

## 5 秒主测试

[原始数据](nvidia/paired7-5.jsonl)包含 6 对独立进程，按 AB、BA 交替，每进程首次推理后预热 5 次、测量 30 次。下表将每版 180 次热运行合并，采用最近秩分位数，时间单位为 ms。

| 版本 | 预处理 P50 | 推理 P50 | 端到端 P50 | P95 | P99 | 最大 | 低于 20 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧 | 1.231 | 18.577 | 19.820 | 20.080 | 20.706 | 21.662 | 160/180 |
| 新 | 0.497 | 17.441 | 17.935 | 18.541 | 19.769 | 19.794 | 180/180 |

新版本在 6 对测试中端到端 P50、P95 均较低，各对降幅中位数分别为 9.33% 和 7.74%。按进程取 P50 的中位数为 19.810 → 17.980 ms，与上表合并样本的计算方式不同。本轮旧版的中位数也低于 20 ms，不能直接拿上轮 20.51 ms 的历史值计算本轮收益。

## 连续运行的波动

每组另预热 5 次。表中列出端到端合并样本统计。所有数据保留慢请求。

| 测试 | 旧版 P50 / P95 ms | 新版 P50 / P95 ms | 新版低于 20 ms |
|---|---:|---:|---:|
| [单进程 200 次](nvidia/sustain7.json) | — | 18.02 / 33.50 | 138/200 |
| [两对进程各 200 次](nvidia/paired7-200.jsonl) | 25.26 / 31.97 | 25.37 / 32.07 | 89/400 |
| [两对各 200 次复测](nvidia/paired7-repeat.jsonl) | 34.21 / 48.74 | 27.77 / 44.34 | 33/400 |

最后一组同时每 500 ms 采集[整卡计数器](nvidia/gpu7.csv)，多次达到 100% 利用率，已用显存从约 5.8 GiB 以下增加到 11 GiB 以上。整卡计数器无法区分进程开销。没有固定 GPU 频率、调整电源设置或终止其他程序。复测中新版预处理 P50 为 0.74 ms，推理 P50 为 26.78 ms。5 秒短测已满足目标，连续运行仍不能保证 20 ms。

[10 秒](nvidia/paired7-10.jsonl)和[35 秒](nvidia/paired7-long.jsonl)分别补测两对，每进程测 30 和 10 次。10 秒端到端 P50 两对中各胜一次，旧版 18.29、25.58 ms，新版 22.79、22.81 ms。35 秒两对均较快，旧版 89.44、93.27 ms，新版 76.86、64.64 ms。样本量和负载波动限制了外推。

## 实现和验证

- [WAV 读取](../../crates/sensevkoice-audio/src/lib.rs)由 hound 校验格式后分块解码 PCM16。[特征提取](../../crates/sensevkoice-audio/src/features.rs)借用识别器现有的 Rayon 线程池分块处理独立帧，各工作线程独立使用 FFT 缓冲区。串行与并行输出逐元素一致，PCM16 跨块读取、截断检测及参考音频测试通过。
- [NVIDIA FP16 投影](../../crates/sensevkoice-model/src/fast/nv_gemm.rs)将双缓冲扩展到 25056 列的 CTC，尾块所有线程参与同步，越界列跳过写入。在共享内存足够的设备上，69 层前馈网络的降维和残差相加合并，保留中间 FP16 舍入、FP32 累加和第 49 层的特殊精度。测试覆盖 CTC 尾块、非零残差和通用投影的逐元素对照。
- 不超过 128 帧时，[短序列注意力](../../crates/sensevkoice-model/src/fast/qk_nv_short.wgsl)使用 8 × 8 分块。1、17、87、128、129、257 帧均与通用实现逐元素一致。
- 中、英、日、韩、粤各测试自动及指定语言，另测 35 秒自动模式。11 组的 token、文本、语言、情绪和事件与第六轮完全一致。中、韩各 212 个张量的误差统计逐行一致，参考帧预测匹配 98/98 和 81/81。所有计时运行无 token 漂移或回退。尚未在大规模语料上测量字错率。

## 复现

将旧版 CLI 另存为 `scratch/before7.exe`，每次使用新的输出文件名。以下命令在仓库根目录执行，音频参考测试需预先准备参考数据。

~~~sh
cargo build --release -p sensevkoice-cli
cargo test --release -p sensevkoice-audio -p sensevkoice-model --lib
cargo test --release -p sensevkoice-audio --lib -- --ignored
cargo test --release -p sensevkoice-model --lib nvidia_ -- --ignored --test-threads=1
python tools/bench/paired.py scratch/before7.exe target/release/sensevkoice.exe scratch/check7.jsonl --input scratch/5.wav --pairs 6 --verify
python tools/bench/paired.py scratch/before7.exe target/release/sensevkoice.exe scratch/check7-long-run.jsonl --input scratch/5.wav --pairs 2 --iterations 200 --verify
~~~
