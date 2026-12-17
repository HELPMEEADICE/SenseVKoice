# SenseVKoice 原生引擎验收

2026-12-18 · Windows x86_64 · Core i9-14900HX · Intel 集成显卡（101.7095）· RTX 5080 Laptop（621.47）· MSYS2 UCRT64 Rust 1.100.0

原版为 `84fbec5e5d766984e24e5774cf8921863643dcad`。重构在 `codex/native-engine`，本报告测量的完整 Release 源码为 `07972ba`。后续新增加载器测试和验证工具。原版 CLI 和参考模型相互独立。重建与回滚可在单独目录运行 `git worktree add --detach ../svk-original 84fbec5`，然后在该目录执行 `cargo build --release --locked`。原版权重和样本可复用。请勿用切换分支覆盖未提交的修改。

## 可执行文件和依赖

| 项目 | 原版 | 原生版 |
|---|---:|---:|
| 干净目标目录 Release 构建 | 214.006 s | 11.557 s |
| 默认 Release EXE | 214,512,982 B | 4,762,112 B |
| 去符号 EXE | 118,233,088 B | 4,762,112 B |
| Cargo.lock 包记录（含工作区） | 724 | 94 |

两次构建均使用本机已有的 Cargo 下载缓存和新的目标目录。构建期间存在其他进程，时间仅代表本次测量。原生 EXE 约 4.54 MiB，相对原版去符号文件减少 95.97%。其 SHA-256 为 `80a4d3cfe23cbdafac177d9a4a73e272a034a36351756f7ef20cd18173a78e56`。MinGW 重建时 PE 时间戳等可能导致散列不同。

- EXE 包含 36 个离线 SPIR-V 文件，文件长度合计 360,620 B。无运行时着色器编译器、UPX 或额外推理 DLL。CPU 回退进程实测仅加载 EXE 和系统目录下的模块。GPU 使用系统 Vulkan Loader 与显卡驱动。单独构建的 C 和 Python 绑定不参与 CLI 运行。
- FP32 权重 936,100,028 B，可选混合 FP16 权重 472,608,398 B，词表 315,894 B，归一化参数 11,203 B。权重未嵌入 EXE。
- [工作区依赖树](tree.txt)及 Cargo metadata、Cargo.lock 和活动源码均已核查。未发现 Burn、CubeCL、pliron、wgpu、naga 及其相关系列包。重复版本为 syn、windows-link、windows-sys，分别来自不同版本要求的宏和 Windows 依赖。开发与参考脚本保留独立 PyTorch 参考环境。
- 保留默认优化级别和 panic 展开，启用符号剥离与正常链接器回收。Windows GNU 宿主无需原有额外链接参数。缺少 Vulkan ICD 时自动回退 CPU 已用中文实测，未卸载系统 Loader。

## 逐层精度与识别

使用同一份 FP32 CMVN 特征，中文 94 帧、韩文 77 帧。每次比较 213 项，包括位置编码、70 层各自的注意力投影、FSMN、块输出、最终归一化和 logits。每次另测常规预测。原版诊断程序增加观察点的[补丁与复现步骤](README.md)不影响计时用 EXE。

| 模式 | 对 PyTorch 最低余弦（中 / 韩） | 对同精度原版最低余弦（中 / 韩） | 对原版帧 ID（中 / 韩） |
|---|---|---|---|
| CPU FP32 | 1 / 1 | 0.9999999999 / 1 | 98/98 · 81/81 |
| Intel FP32 | 1 / 1 | 1 / 1 | 98/98 · 81/81 |
| Intel FP16 | 0.9998721157 / 0.9999495460 | 0.9999999781 / 0.9999999785 | 98/98 · 81/81 |
| Intel INT8 | 0.9922507603 / 0.9983000187 | 0.9999999798 / 0.9999999787 | 98/98 · 81/81 |
| NVIDIA FP32 | 1 / 1 | 1 / 1 | 98/98 · 81/81 |
| NVIDIA FP16 | 0.9999972951 / 0.9999985525 | 0.9999999792 / 0.9999999795 | 98/98 · 81/81 |

表中 1 为保留十位小数后的数值。混合精度最终归一化的观测值包含转为半精度的舍入，原版诊断点在转换前。FP32 余弦门槛为 0.9999，混合精度为 0.99。两套参考共 5,112 个比较通过。逐张量最大绝对误差、平均绝对误差、相对 L1 和余弦见 [PyTorch CSV](native-vs-pytorch.csv) 和[同精度原版 CSV](native-vs-original.csv)。[逐帧与折叠结果](frame-agreement.csv)中，Intel INT8 韩语对 PyTorch 为 80/81 帧，与原版 INT8 为 81/81 帧。所有折叠序列一致。

[72 组 CLI 回放](agreement.csv)逐项对照了[原版输出](original-recognition.jsonl)。六种模式各跑中、英、日、韩、粤五语自动与指定语言、中文关闭 ITN 和 stdin 流式。Token、文本、语言、情绪、事件及流式部分与最终事件均与对应原版一致。Intel INT8 的日语和粤语在原版就与 FP32 存在差异。早期移植曾在这四组偏离原版，恢复子组归一化求和顺序后通过。没有独立人工标注，不能由此推断 CER 或 WER。

## 验证环境与边界

- `cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets`、`cargo test --workspace`、`cargo build --release --locked` 通过。Clippy 使用匹配的 Rust 1.100.0 Windows GNU 工具链。常规套件 31 项通过，11 项需本地模型、音频或 GPU。
- 两块 GPU 使用 Khronos 验证层及同步检查。另在 NVIDIA 上用 `SVK_PORTABLE=1` 验证通用 FP32 和 FP16 的中韩逐层结果。C 和 Python 绑定均在本机加载并识别中文，返回相同 Token。
- Windows x86_64 GNU 已实际运行。Windows x86_64 MSVC、Windows ARM64 MSVC、Linux x86_64 GNU、Linux ARM64 GNU 完成 CLI 的 `cargo check`。未在这些目标链接或运行。AVX-512、ARM NEON、AMD 和其他独立显卡未实机验证。当前 CPU 为 AVX2/FMA。
- [构建和着色器说明](../../../crates/sensevkoice-model/src/vulkan/README.md) · [回归命令](../../../tools/bench/README.md) · [总体架构](../../ARCHITECTURE.md)
