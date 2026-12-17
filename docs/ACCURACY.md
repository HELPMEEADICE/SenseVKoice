# 数值对齐与回归

原生 Rust 与 Vulkan 版本见[2026 年 12 月 18 日验收报告](performance/native/RESULTS.md)。以下保留历史记录。

2026-12-16，Windows x86-64。评估使用 [SenseVoiceSmall 官方样本](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/tree/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example)。没有独立人工标注，因此只能报告实现间的一致性，不能推断 CER 或 WER。

当前版本实测见[子组投影、常驻 CTC 与准确性](performance/ROUND3.md)。上一版 WGSL 路径的中韩逐层误差、五语对照与原始数据见[优化报告](performance/OPTIMIZATION.md)。下文保留通用 Burn 路径基线。

## 中文样本

- 48 kHz WAV 经 Rust 窗函数 sinc 重采样后，与 SciPy 参考 PCM 的余弦相似度为 0.999980906456。重采样滤波器存在差异。
- 固定相同的 16 kHz PCM，比较 Kaldi 原生 FBank、LFR 与 CMVN。三者最大绝对误差分别为 2.7561e-4、2.7561e-4、4.2588e-5。详见[音频报告](audio/README.md)。
- 固定相同的 94 × 560 特征，运行 PyTorch FP32 原版编码器和 Burn CPU、Intel、NVIDIA。每组读取位置编码、70 个注意力分支、70 个 FSMN 分支、70 个块输出和最终 logits，共 212 个张量。五组的 98 帧均与 PyTorch 一致，CTC 折叠后的 18 个 ID 完全一致。[逐层 CSV、相对 L1、均值、最大绝对误差及余弦相似度](model/validation.md)。
- 通过实际 WAV 路径独立测试五组，均识别为“开放时间早上9点至下午5点。”，标签为 zh、NEUTRAL、Speech。关闭 ITN 后 CPU 输出“开饭时间早上九点至下午五点”。条件会影响用词。

## 混合精度回归

首轮仅使用中文无法发现溢出。韩语样本在第 49 个索引处的前馈输出使 FP16 失效，原始 PyTorch 层输出绝对值达到 68,096.40。将该块前馈网络保留为 FP32 后，Intel 与 NVIDIA 的韩语参考比较各通过 212 个张量检查、81/81 帧和完整 CTC 序列检查。其他层仍使用混合精度。预测前在设备上检测 FP16 logits 是否有限。

回归要求 FP32 每个张量余弦相似度至少 0.9999，混合 FP16 至少 0.99，并且折叠序列严格相等。阈值留出多层舍入累积空间，依据见[模型检查](model/README.md)。测试不能排除更长录音或其他语言上的偏差。

## 多语言

运行 `python -X utf8 tests/multilingual.py --device NVIDIA`。该脚本固定五个官方 MP3 的哈希并转为 WAV，对每个样本分别使用自动识别和手动指定语言。对比相同条件下的 Burn CPU FP32 与 RTX 5080 Vulkan 混合 FP16。中文、英文、日语、韩语和粤语全部自动识别出相应语言，10/10 组的折叠 token 序列完全一致。[原始输出](model/multilingual.jsonl)。日语在指定语言和 auto 下的文本有差异，两种设备上都能复现。

## Intel 混合 INT8

[第四轮](performance/ROUND4.md)记录量化策略筛选、逐帧与 CTC 折叠后差异。该路径默认关闭。
