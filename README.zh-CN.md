# SenseVKoice

VK 代表 Vulkan。SenseVKoice 使用原生 Rust 在本地运行 SenseVoice Small。CPU 使用 FP32 并在运行时选择 SIMD 指令。GPU 使用 Vulkan 和内嵌的 SPIR-V，支持 FP32、混合 FP16 和可选的 Intel 混合 INT8。CPU 推理无需 Vulkan 驱动。

## 首次使用

准备 Rust stable、原生链接器和对应显卡的 Vulkan 驱动。Windows 本机实测使用 MSYS2 UCRT64。以下命令从仓库根目录执行。下载脚本需要 Python 3.11+。请先阅读 [FunASR 模型许可](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)。

```powershell
cargo build --release --locked
python tools/download.py
```

默认从 [ModelScope](https://www.modelscope.cn/models/HELPMEEADICE/SenseVoiceSmall-SenseVKoice-Safetensors) 下载 FP32、混合 FP16 权重、词表和归一化参数（共约 1.41 GB），可直接用于推理，无需安装 PyTorch 或手动转换。脚本固定模型版本并校验 SHA-256，已有文件校验通过则跳过，不匹配则停止并保留原文件。需要自行转换时，可用 `python tools/download.py --original` 从 Hugging Face 下载原始文件。

使用自己的 WAV 文件时，可直接运行下方的 `test.wav` 示例。如需中文示例音频，运行以下命令从 Hugging Face 下载并生成 WAV。

```powershell
python -m pip install soundfile numpy
python tools/download.py --sample
.\target\release\sensevkoice.exe devices
.\target\release\sensevkoice.exe transcribe models/sensevoice-small/zh.wav --json
```

离线部署只需可执行程序以及模型目录中的 model.safetensors、tokens.txt 和 am.mvn。可用 --model-dir 指定目录。Linux 下使用 target/release/sensevkoice。

```powershell
.\target\release\sensevkoice.exe info
.\target\release\sensevkoice.exe transcribe test.wav --backend vulkan --device NVIDIA --precision fp16 --language auto --json
.\target\release\sensevkoice.exe transcribe test.wav --backend cpu --threads 4 --no-itn
.\target\release\sensevkoice.exe benchmark --input test.wav --all-devices --warmup 5 --iterations 30 --json
```

--device 支持编号或唯一名称片段。默认优先独显、核显，然后回退 CPU。显式指定 Vulkan 时可加 --cpu-fallback。请以 JSON 的 backend、device、precision 和 fallback_reason 判断实际路径。输入支持 PCM16 或 float32 WAV。语言可选 auto、zh、en、ja、ko、yue。默认启用 ITN。长音频按低能量位置分段，跨段词可能受影响。

## 流式识别

`stream` 从标准输入连续读取 16 kHz、单声道、有符号 16 位小端 PCM（无 WAV 文件头）。以下示例在 Windows 的 cmd.exe 中执行，避免旧版 PowerShell 管道改写二进制音频。第一条用 FFmpeg 按原速播放示例文件给识别器，后两条用于查看录音设备并接入麦克风。请替换实际设备名。

```bat
ffmpeg -loglevel error -re -i models/sensevoice-small/zh.wav -ar 16000 -ac 1 -f s16le - | target\release\sensevkoice.exe stream --json
ffmpeg -list_devices true -f dshow -i dummy
ffmpeg -f dshow -i audio="麦克风设备名" -ar 16000 -ac 1 -f s16le - | target\release\sensevkoice.exe stream --language zh
```

默认逐行显示临时文字和定稿。加 `--json` 后每行一个事件，同一 `segment` 的新文字覆盖旧文字，只有 `is_final` 为真时才追加到最终文本。关闭输入流会提交尾段。

```json
{"segment":0,"is_final":false,"text":"开放时间早上9点。"}
{"segment":0,"is_final":true,"text":"开放时间早上9点至下午5点。"}
```

默认每收到 800 毫秒音频就用离线模型重新识别当前片段。调大 `--interval-ms` 可降低计算量，设为 0 只输出定稿。音量连续 60 毫秒超过约 −50 dBFS 时开始识别，连续安静 600 毫秒、片段达到 10 秒或输入结束时定稿。简单音量检测可能漏掉轻声，强制切段也可能截断词语。

Rust 中用 `let mut stream = recognizer.stream(800)?;` 创建会话，按任意块长传入归一化的 16 kHz 单声道 f32 样本，逐次调用 `stream.push(&samples)?`，最后调用 `stream.finish()?`。两者均返回事件列表。推理是同步的，建议在录音回调之外执行。

## Vulkan 加速

识别 JSON 中的 `encoder` 字段显示 `spirv`（Vulkan）或 `native`（CPU）。
默认下载的混合精度权重可加快 FP16 加载。请保留 FP32 文件供 CPU 回退。仅在自行更换权重时，才需要删除旧的混合精度文件并用 `python tools/pack/pack.py models/sensevoice-small` 重新生成。

普通构建无需安装着色器编译器。修改 GLSL 后，请按[架构与开发说明](docs/ARCHITECTURE.md)重新生成并验证 SPIR-V。

NVIDIA 识别器释放时会在用户本地缓存目录保存 Vulkan 驱动的计算管线缓存，供下次启动时复用。可将 `SVK_PIPELINE_CACHE_DIR` 设为 `off` 关闭持久化，或指定仅当前用户可写的绝对路径。详见[启动与缓存说明](crates/sensevkoice-model/src/vulkan/README.md#nvidia-startup)。

如果 Intel 核显 FP16 连续推理很快，但间隔约 300 毫秒后明显变慢，可在创建常驻识别器前设置 `$env:SVK_INTEL_KEEP_ALIVE_MS='350'`。该选项默认关闭。开启后，每次预测成功都会重新计时，等待下一次请求时定期清零独立的 2 MiB GPU 缓冲区，以减少降频造成的长尾。这会增加耗电和 GPU 占用。可设 11–1000 毫秒，设为 `0` 后重新创建识别器即可关闭。详见[使用条件和开销](crates/sensevkoice-model/src/vulkan/README.md#intel-request-gaps)。

普通转写的 JSON 中，`resident: true` 表示编码器至 CTC 归约的中间结果留在 GPU，每段只读回最终帧 ID。`subgroup_fp16: true` 表示使用 Intel 子组半精度投影。若需要降低累加误差，在构建识别器前设置 `$env:SVK_WIDE_ACCUM='1'`，仍保留半精度权重和设备端 CTC。用 `Remove-Item Env:SVK_WIDE_ACCUM` 恢复默认。

## 集成和验收

[Rust 示例](crates/sensevkoice/examples/recognize.rs) 支持模型复用。单声道 f32 和 i16 分别调用 transcribe_pcm 和 transcribe_i16。可选 C 和 Python 用法见 [英文文档](README.md)。

- [原生引擎实测与验收](docs/performance/native/RESULTS.md)
- [架构与接口](docs/ARCHITECTURE.md)
- [开发进度及限制](docs/PROGRESS.md)
- [性能与内存](docs/BENCHMARK.md)
- [精度与逐层误差](docs/ACCURACY.md)
- [技术决策与许可](docs/DECISIONS.md)

SenseVKoice 代码采用 [GNU 通用公共许可证第 3 版](LICENSE)（仅限第 3 版，`GPL-3.0-only`）。版权所有 © 2026 SenseVKoice 贡献者。模型及其衍生权重适用独立条款，未随仓库分发。

## Intel 混合 INT8

在支持 FP16、子组操作和有符号整数点积的 Intel Vulkan 1.3 设备上可显式启用。使用现有权重，加载时在 GPU 上打包，无需另行转换。Rust 配置使用 `.precision(Precision::Fp16).intel_int8(true)`。JSON 的 `precision` 表示基础浮点精度，`int8_projections` 表示实际启用了混合投影。量化可能改变识别结果，默认关闭。

~~~powershell
target/release/sensevkoice transcribe models/sensevoice-small/zh.wav --backend vulkan --device Intel --precision fp16 --intel-int8 --json
~~~

查看[交替实测、逐层误差和尾延迟](docs/performance/ROUND4.md)。
