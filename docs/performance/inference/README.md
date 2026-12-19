# CPU 稀疏下投影、NVIDIA 权重布局与音频前端实测

2026-12-19，Windows x86-64，Core i9-14900HX、Intel UHD Graphics 101.7095、RTX 5080 Laptop 621.47。基线为 `32b722a`，最终实现为 `92c4a3e`。使用同一套 SenseVoice Small 权重，自动语言，ITN 开启。CPU 为 4 线程 FP32，GPU 为 Vulkan 混合 FP16，未启用 INT8。下表单位均为毫秒，箭头左侧是基线。

**5 秒常驻预测的中位耗时，CPU 降低 22.2%，NVIDIA 降低 26.6%。** Intel 固定长度的模型推理没有稳定改善。原始 48 kHz WAV 的端到端延迟还受重采样影响，见下方独立测试。

## 常驻模型逐次交替

[逐对数据](resident.jsonl)中的 `pairs_ms` 按旧版、新版存放。两个进程各加载一次模型，串行交替执行 AB、BA。先各预测一次，CPU 和 Intel 各预热 4 次，NVIDIA 各预热 8 次。计时包含条件输入、编码器、CTC 和取回帧 ID，特征提前算好，进程通信在计时区间外。逐次检查稳定性，跨版本要求未经 CTC 折叠的每帧 ID 一致。中位数取中间两项的平均值，降幅按两版中位数之比计算，P95 取最近秩。

| 设备 | 时长（秒） | 帧 | 中位数 | 降幅 | P95 | 新版更快 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 21 | 39.078 → 32.759 | 16.2% | 42.032 → 35.305 | 30/30 |
| CPU | 5 | 87 | 118.427 → 92.125 | 22.2% | 128.646 → 100.588 | 30/30 |
| CPU | 10 | 171 | 228.449 → 181.357 | 20.6% | 342.964 → 514.304 | 27/30 |
| NVIDIA | 0.30 | 9 | 14.730 → 10.382 | 29.5% | 16.284 → 11.651 | 56/60 |
| NVIDIA | 0.66 | 15 | 13.813 → 12.301 | 10.9% | 16.271 → 14.963 | 53/60 |
| NVIDIA | 1 | 21 | 12.688 → 10.793 | 14.9% | 15.755 → 11.921 | 58/60 |
| NVIDIA | 5 | 87 | 17.775 → 13.044 | 26.6% | 22.045 → 16.431 | 52/60 |
| NVIDIA | 10 | 171 | 23.398 → 17.045 | 27.2% | 31.051 → 22.540 | 56/60 |
| NVIDIA | 30 | 504 | 47.495 → 38.988 | 17.9% | 70.245 → 50.119 | 54/60 |
| Intel | 5 | 87 | 65.403 → 63.965 | 2.2% | 73.721 → 73.049 | 15/30 |
| Intel | 10 | 171 | 104.192 → 104.489 | −0.3% | 107.271 → 158.920 | 13/30 |

### 尾延迟复测

[另行加长测试](tails.jsonl)保留所有慢请求。CPU 和 Intel 预热 6 对，NVIDIA 预热 12 对。未锁定频率或隔离其他桌面负载。第一次 CPU 10 秒的 P95 变慢，加长后方向反转，不能保证每轮尾延迟都降低。Intel 10 秒组两次的 P95 均上升，固定长度的计算内核保持原样，暂无证据将波动归因于某个算子。

| 设备与时长 | 中位数 | P95 | 新版更快 |
|---|---:|---:|---:|
| CPU 10 秒 | 218.769 → 173.080 | 415.737 → 237.784 | 78/80 |
| NVIDIA 5 秒 | 13.382 → 10.269 | 20.528 → 14.948 | 236/250 |
| Intel 10 秒 | 113.460 → 113.726 | 138.785 → 154.578 | 41/80 |

## 瓶颈与实现

- **CPU 前馈网络。** 5 秒样本的 70 层 ReLU 输出只有约 5.88% 元素非零，按 AVX2 内核的 6 帧成组后，约 15.90% 的通道需要参与计算。复用 QKV 暂存区列出有效通道，按原顺序做 FMA。另将权重面板对齐到 64 字节，合并残差与相邻的写回操作。局部插桩中，FFN 下投影由约 32.7 降到 13.8，新值已含残差。AVX-512、NEON 和标量仍用密集下投影，本机验证的是 AVX2/FMA。
- **NVIDIA 投影。** 整图时间戳会受相邻调度影响。88 帧的临时诊断中，单独重放 70 层 QK 约 0.28，FFN 扩张和收缩分别约 1.61、1.79。该筛选使用固定形状和真实权重，省略其他调度，不能将各组时间相加当作整图耗时。比较了分块、展开和行列布局后，选择在上传时把每个 16×8 FP16 权重片段按列连续存放。无需改模型文件或保留第二份显存权重。少于 16 帧时，通用内核分散读取新布局曾导致耗时翻倍，最终改为 8 列、4 行的工作组顺序读取，保留标量 FMA 顺序。FP32、关闭协作矩阵及不支持该能力的设备走原布局。
- **变长流式输入。** 第 17 个不同长度曾清空 16 份录制并重建缓冲区。现在只重录最久未使用的槽，在上一轮栅栏完成后复用该槽的描述符。容量不足和诊断仍全量失效。独立的 NVIDIA FP16 变长实验先预热 5 种长度，再对 24 种新长度各预测两次，第 17 种长度首次与立即重放的差值两轮从 47.09、18.77 降到 0.60、1.43。此处只对照缓存改动。16 kHz PCM 调用直接借用输入，5 秒少复制 320,000 字节。
- **Intel 核显。** 98 帧时间戳中，FFN 扩张约 21、收缩约 13、QKV 约 14。另试过改变循环展开、工作组遍历和稀疏掩码粒度，跨长度的整图计时没有稳定收益，未采用。当前主要收益是复用加载缓冲区和改善非 16 kHz 输入处理。
- **音频。** 重采样按相位周期索引，批量处理同相位的 16 个窗口，保持各输出的累加顺序。双声道随读随混合，浮点 WAV 分块解码。[每轮重新打开 WAV 的 24 对实测](official.csv)仅计读盘、解码与重采样，中文 48 kHz 由 6.549 降至 1.058，英文 8.406 降至 1.354，韩文 32 kHz 由 3.611 降至 0.514。16 kHz 单声道 PCM16 由 0.042 变为 0.043。各样本 PCM 的 f32 位模式一致。

## CLI 与加载开销

[独立进程记录](runs.csv)使用 `32b722a` 与完成热推理优化的 `38bd746`，尚未加入后续加载缓冲区复用。每种[固定时长输入](inputs.json)运行 3 对，每个进程先首推，预热 5 次，再计时 30 次。下文的 CLI 分位数取各进程对应分位数的中位数。CPU 5 秒的推理 P50 为 108.854 → 84.496，P95 为 124.428 → 88.659。NVIDIA 5 秒的推理 P50 为 14.423 → 14.255，独立进程差异很大，其中一对新版更慢。常驻对照能缩短两个版本的测量间隔。

使用官方 5.616 秒 48 kHz 中文 WAV 对照最终版本，每种设备 3 对，预热 5 次，计时 25 次。端到端含读文件、预处理、推理和解码，加载和首次调用单列在原始 JSONL。首次、预热和计时均无 token 变化或后端回退。

| 设备与记录 | 推理 P50 | 端到端 P50 | 端到端 P95 |
|---|---:|---:|---:|
| [NVIDIA](zh-NVIDIA.jsonl) | 12.755 → 8.142 | 21.425 → 11.058 | 24.232 → 18.070 |
| [Intel](zh-Intel.jsonl) | 68.569 → 69.599 | 76.062 → 71.559 | 96.628 → 96.212 |

[加载单独对照](loads.csv)按旧版、仅优化热路径、最终版和反向顺序交替四轮，对应文件中的 before、after、load。NVIDIA 加载中位数依次为 503.0、679.3、348.4，Intel 为 376.2、373.5、297.4。最终版跨张量复用已初始化的读取缓冲区，原地给 CTC 每行补一个零。未清系统文件缓存，首次推理还可能包含驱动编译，不能据此推断冷盘或首次安装延迟。

## 正确性与复测

[28 段输入及 SHA-256](ids.csv)覆盖 5–587 帧和中、英、日、韩、粤语。三个后端各自对照同后端旧版，均为 2,696/2,696 帧一致。5 秒流式 PCM 的 6 条事件也逐项一致。NVIDIA 另对照了仅有 FP32 权重时转半精度、禁用协作矩阵、强制可移植内核三种情况。有限样本不能代表全语料 CER 或 WER。

工作区 Release 测试含本地参考和硬件测试共 54 项通过。按[验证说明](../../../crates/sensevkoice-model/src/vulkan/README.md)启用 Khronos 层和同步验证，在第二个 GPU 索引上另跑 10 项硬件测试，日志中未见验证错误。普通计时关闭验证层。

在独立目录构建基线。将新版 `crates/sensevkoice/examples/frames.rs` 复制到基线工作树以支持 CPU 计时，基线模型和音频代码不变。将基线的 frames 示例和 CLI 分别保存为 `scratch/frames-before.exe` 和 `scratch/before.exe`。以下命令从新版项目根目录运行，输出路径应尚不存在。1 秒和 30 秒输入由 `tools/bench/native_matrix.py` 生成，0.30 和 0.66 秒取 5 秒 WAV 开头的 4,800 和 10,560 个采样点。

~~~powershell
cargo build --release --locked
cargo build --release --locked --example frames
python tools/bench/fixtures.py
$env:RAYON_NUM_THREADS='4'
python tools/bench/resident.py scratch/frames-before.exe target/release/examples/frames.exe scratch/check-cpu.jsonl --device cpu --input scratch/5.wav scratch/10.wav --exact --warmup 4 --pairs 30
python tools/bench/resident.py scratch/frames-before.exe target/release/examples/frames.exe scratch/check-nv.jsonl --device NVIDIA --input scratch/5.wav scratch/10.wav --exact --warmup 8 --pairs 60
python tools/bench/resident.py scratch/frames-before.exe target/release/examples/frames.exe scratch/check-ig.jsonl --device Intel --input scratch/5.wav scratch/10.wav --exact --warmup 4 --pairs 30
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/check-wav.jsonl --device NVIDIA --input models/sensevoice-small/zh.wav --verify --warmup 5 --iterations 25 --pairs 3
~~~
