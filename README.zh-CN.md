# SenseVKoice

VK 代表 Vulkan。项目通过 Rust、Burn 和 WGPU 在本地运行 SenseVoice Small，提供 Vulkan FP32、混合 FP16 和 Flex CPU FP32。推理不需要 Python、PyTorch、ONNX Runtime、CUDA Toolkit 或 HTTP 服务。

## 首次使用

准备 Rust stable、原生链接器和对应显卡的 Vulkan 驱动。Windows 本机实测使用 MSYS2 UCRT64。以下命令从仓库根目录执行。模型转换使用独立的 Python 3.11+ 环境和 curl。请先阅读 [FunASR 模型许可](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)。

```powershell
cargo build --release --locked
python -m pip install torch numpy sentencepiece safetensors soundfile
python tools/download.py --sample
python tools/convert/convert.py models/sensevoice-small
.\target\release\sensevkoice.exe devices
.\target\release\sensevkoice.exe transcribe models/sensevoice-small/zh.wav --json
```

下载脚本固定版本并检查 SHA-256。离线部署只需可执行程序以及模型目录中的 model.safetensors、tokens.txt 和 am.mvn。可用 --model-dir 指定目录。Linux 下使用 target/release/sensevkoice。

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

默认启用共享 Burn 设备的 WGSL 编码器。识别 JSON 中的 encoder 字段显示 wgsl 或 burn。可在模型转换后运行 `python tools/pack/pack.py models/sensevoice-small` 生成可选的混合精度权重，加快 FP16 加载。建议保留原始 FP32 文件供 CPU 回退。修改模型后应删除旧的混合精度文件并重新生成。

在 PowerShell 中设置 `$env:SVK_BURN_ONLY='1'` 可在新建识别器时恢复通用 Burn 路径。用 `Remove-Item Env:SVK_BURN_ONLY` 恢复默认。详见[最新性能和精度实测](docs/performance/ROUND3.md)。

普通转写的 JSON 中，`resident: true` 表示编码器至 CTC 归约的中间结果留在 GPU，每段只读回最终帧 ID。`subgroup_fp16: true` 表示使用 Intel 子组半精度投影。若需要降低累加误差，在构建识别器前设置 `$env:SVK_WIDE_ACCUM='1'`，仍保留半精度权重和设备端 CTC。用 `Remove-Item Env:SVK_WIDE_ACCUM` 恢复默认。

## 集成和验收

[Rust 示例](crates/sensevkoice/examples/recognize.rs) 支持模型复用。单声道 f32 和 i16 分别调用 transcribe_pcm 和 transcribe_i16。MinGW 宿主程序必须在最终链接时应用 [build.rs](build.rs) 中的参数。可选 C 和 Python 用法见 [英文文档](README.md)。

- [架构与接口](docs/ARCHITECTURE.md)
- [开发进度及限制](docs/PROGRESS.md)
- [性能与内存](docs/BENCHMARK.md)
- [精度与逐层误差](docs/ACCURACY.md)
- [技术决策与许可](docs/DECISIONS.md)

SenseVKoice 代码采用 [GNU 通用公共许可证第 3 版](LICENSE)（仅限第 3 版，`GPL-3.0-only`）。版权所有 © 2026 SenseVKoice 贡献者。模型及其衍生权重适用独立条款，未随仓库分发。

## Intel 混合 INT8

在支持 FP16 和子组的 Intel Vulkan 设备上可显式启用。使用现有权重，加载时在 GPU 上打包，无需另行转换。Rust 配置使用 `.precision(Precision::Fp16).intel_int8(true)`。JSON 的 `precision` 表示基础浮点精度，`int8_projections` 表示实际启用了混合投影。量化可能改变识别结果，默认关闭。

~~~powershell
target/release/sensevkoice transcribe models/sensevoice-small/zh.wav --backend vulkan --device Intel --precision fp16 --intel-int8 --json
~~~

查看[交替实测、逐层误差和尾延迟](docs/performance/ROUND4.md)。
