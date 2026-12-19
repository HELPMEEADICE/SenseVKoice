# Intel FP16 的 10 秒尾延迟与 NVIDIA 首次推理

2026-12-19，Windows x86-64，Core i9-14900HX、Intel UHD Graphics 101.7095、RTX 5080 Laptop 621.47。基线为 `8dfdbb2`，本轮推理代码为 `a9e167e`。SenseVoice Small 使用同一套本地权重、自动语言、ITN 和 Vulkan 后端。输入是从官方中文 WAV 重采样、重复并截成的 10 秒 PCM16，共 171 帧。表内数据单位为毫秒，箭头左侧为基线。未锁频或调整驱动电源策略。

## NVIDIA 首次推理

首推在新建的识别器中执行。下表中的首推仅计推理，首次完整转写还包含打开 WAV、预处理和解码。总等待取每次模型加载加首次完整转写之和，再求中位数。两个分量的中位数相加不一定等于总等待的中位数。

### 模拟需要重新编译管线

每组 6 对新进程，交替 AB、BA。[逐进程数据](cold.csv)中每次启动使用独立的空应用缓存目录，同时仅在测试构建中改变 SPIR-V 文件头的生成器编号，尽量避开已有驱动缓存。没有删除系统缓存，驱动仍可自行复用内部数据。该结果衡量重新编译的场景，不能代表每次普通启动。

| 精度 | 模型加载 | 首推 | 首推降幅 | 加载加首次完整转写 | 总等待降幅 |
|---|---:|---:|---:|---:|---:|
| FP32 | 544.913 → 576.933 | 811.968 → 154.551 | 81.0% | 1365.196 → 730.974 | 46.5% |
| FP16 | 377.942 → 491.460 | 484.543 → 82.433 | 83.0% | 858.020 → 580.552 | 32.3% |

FP32 首推插桩曾观察到一次 382 毫秒的预测中，创建管线就耗时 367 毫秒。新版在上传检查点时用最多两个线程编译常用管线。拿到实际输入长度后，再并行创建所需的 FP32 分块投影和注意力管线。这会增加部分加载时间，尤其在 FP16 上，因此同时列出总等待。没有提前跑一遍模型。

### 普通 Release 程序连续启动

使用未插桩的 CLI，每次启动一个新进程，不设置额外预热。[原始数据](launch.csv)中第 0 对使用空的应用目录，驱动本身可能已有缓存。FP32 和 FP16 的应用缓存按精度隔离。第 0 对 FP32 的首推是 274.395 → 25.841，FP16 则是 20.900 → 57.345。单次启动差异很大。

下表取其后 8 对新进程的中位数。新版复用上个进程正常退出时保存的驱动数据，基线始终只用进程内缓存。没有将第 0 对混入缓存命中统计。

| 精度 | 模型加载 | 首推 | 首推降幅 | 加载加首次完整转写 |
|---|---:|---:|---:|---:|
| FP32 | 515.191 → 531.038 | 36.682 → 19.482 | 46.9% | 550.586 → 551.414 |
| FP16 | 401.627 → 394.422 | 22.204 → 16.896 | 23.9% | 428.178 → 412.896 |

已有缓存时，模型加载占总等待的大头。FP32 这组的总等待基本持平。长期运行的服务仍宜复用同一个识别器。缓存位置、校验、回退和关闭方法见[内核说明](../../../crates/sensevkoice-model/src/vulkan/README.md#nvidia-startup)。

## Intel 核显的空闲间隔

在基线上记录了 [144 次 GPU 分段时间戳和驱动频率读数](intel-idle.csv)。同一个常驻进程轮换不同的请求间隔。100 毫秒以内的停顿影响较小，300 毫秒后额外开销集中在前 30 层，符合设备从空闲状态恢复的表现。驱动有时给出未更新的 0 值，不能据此认定瞬时频率。各间隔样本数不同，以下仅用于定位原因。

| 请求间隔 | 次数 | 预测中位数 | GPU 中位数 | 前 30 层中位数 | GPU 外开销中位数 |
|---|---:|---:|---:|---:|---:|
| 0 | 104 | 105.749 | 105.364 | 43.141 | 0.358 |
| 20 | 16 | 106.827 | 106.019 | 43.331 | 0.546 |
| 100 | 16 | 106.489 | 105.967 | 43.345 | 0.653 |
| 300 | 8 | 123.873 | 123.171 | 56.970 | 0.654 |

新版将 Intel FP16 前馈扩张从每线程 8 帧、4 列改为 16 帧、2 列。每对权重可供更多帧复用，仍按原顺序分别累加两组半精度结果。收缩阶段按原先的 8 帧读取，两个 16 位掩码占用一个原有活动字。Q 和 K 在完整的 8 帧块内按时间连续存放，V、不满 8 帧的尾块及量化输出保留原布局。没有后台空转或额外提交请求来维持频率。

## Intel FP16，常驻与端到端

[逐对原始记录](replay.jsonl)由两个进程各自加载一份模型，完成首次预测后交替执行 AB、BA。每次都检查折叠前的帧 ID。计时含条件输入、编码器、CTC 及取回帧 ID，特征预先计算。空闲测试在**每次请求**前等待 300 毫秒，两次相邻请求之间的等待均在计时之外。中位数取中间两项平均值，P95 和 P99 用最近秩。保留全部样本，包括基线连续请求中的 194.595 毫秒以及新版空闲后的 273.148 毫秒。

| 输入与条件 | 中位数 | P95 | P99 | P95 减中位数 | 新版更快 |
|---|---:|---:|---:|---:|---:|
| 10 秒，连续 | 106.166 → 98.038 | 115.145 → 104.869 | 123.925 → 113.160 | 8.979 → 6.830 | 109/110 |
| 10 秒，反向加载 | 107.147 → 98.603 | 112.057 → 104.069 | 114.552 → 106.009 | 4.911 → 5.466 | 75/75 |
| 10 秒，每次间隔 300 毫秒 | 139.517 → 131.674 | 253.544 → 242.756 | 266.903 → 273.148 | 114.027 → 111.082 | 52/70 |
| 5 秒，连续 | 61.384 → 58.156 | 67.060 → 65.157 | 71.254 → 66.172 | 5.676 → 7.001 | 39/40 |

连续 10 秒组不额外预热。反向加载组和 5 秒组预热 6 对，空闲组先加载新版并预热 2 对。**缩短计算时间可以降低这里的 P95，但持续空闲后的长尾仍存在。** 空闲组只有 70 对，P99 等于最大值。

在[另一次单进程持续间隔探针中](sustained.csv)，连续 62 次各间隔 300 毫秒，另有首尾各 4 次连续请求。9 次预测超过 200 毫秒，其 GPU 中位数为 231.01，主机额外开销中位数仅 0.71。第 40 次在多个采样点读到 700 MHz 耗时 252.038，第 50 次读到 800 MHz 耗时 216.883，第 0 次读到 1650 MHz 耗时 105.502。三次频率与耗时的乘积接近。最慢时连最后十层都耗时约 30 毫秒，比连续请求高一倍以上。间隔和设备频率对尾部的影响明显大于主机等待。

[独立进程 CLI](cli-intel-fp16.jsonl)另测 3 对，每个进程加载一次并首推，预热 3 次，再计时 25 次。三个进程各自的端到端 P50 取中位数为 107.096 → 97.886，P95 为 129.669 → 101.231。三对中有两对的 P95 降低，另一对为 110.67 → 119.77。这项包含每次打开 WAV、预处理和解码。

NVIDIA 热推理另测 60 对，预热 6 对，原始样本同在 `replay.jsonl`。FP32 中位数为 9.863 → 9.574，P95 为 11.202 → 10.754。FP16 中位数为 6.809 → 6.663，P95 为 7.035 → 7.079。本轮 NVIDIA 改动集中在创建管线和启动阶段。

## 精度与回归

[28 段音频](ids.csv)覆盖 5–587 帧及中、英、日、韩、粤语。Intel 与 NVIDIA 都分别使用 FP32 和 FP16 对照各自旧版本，每组 2,696 帧，共 10,784 个未折叠帧 ID 完全一致。官方中文 WAV、5 秒及 10 秒输入各检查四种配置，[2,556 个导出张量](trace.jsonl)逐字节相同，含全部层输出与 CTC logits。该结论限于这些输入、设备和驱动。四种配置的流式事件也逐条一致。

全工作区 Release 测试含本地权重和硬件测试共 58 项通过，切换至 Intel 索引再跑 13 项 Vulkan 测试。Khronos 验证层和同步验证均无报错。Rust 格式和严格 Clippy 检查通过。另检查了缓存截断、校验失败、不可用及主动关闭，均可完成预测且帧 ID 不变。宽累加、可移植内核、禁用协作矩阵以及 Intel 混合 INT8 的控制测试通过。

## 复测

在独立目录分别构建 `8dfdbb2` 和新版。把基线的 frames 示例和 CLI 保存为 `scratch/frames-before.exe`、`scratch/before.exe`。以下在新版根目录执行。输出文件须尚不存在。避免同时运行另一个 GPU 基准、编译任务或验证层。

~~~powershell
cargo build --release --locked
cargo build --release --locked --example frames
python tools/bench/fixtures.py
$env:RAYON_NUM_THREADS='4'
$old='scratch/frames-before.exe'
$new='target/release/examples/frames.exe'
python tools/bench/resident.py $old $new scratch/continuous.jsonl --device Intel --input scratch/10.wav --exact --pairs 110 --warmup 0
python tools/bench/resident.py $old $new scratch/reverse.jsonl --device Intel --input scratch/10.wav --exact --pairs 75 --warmup 6 --reverse
python tools/bench/resident.py $old $new scratch/idle.jsonl --device Intel --input scratch/10.wav --exact --pairs 70 --warmup 2 --gap-ms 300 --reverse
python tools/bench/trace_exact.py $old $new --device Intel --input scratch/10.wav models/sensevoice-small/zh.wav scratch/5.wav
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/ig-cli.jsonl --device Intel --precision fp16 --input scratch/10.wav --verify --pairs 3 --warmup 3 --iterations 25
~~~

下面的 NVIDIA 常规启动测试为本次运行分配新缓存目录，使用同一路径启动全部进程。将 `fp32` 改为 `fp16` 可测另一种精度。取第 0 对单列，分别对其余各进程的 `first.inference_ms` 和 `model_load_ms + first.total_ms` 统计中位数。

~~~powershell
$env:SVK_PIPELINE_CACHE_DIR = Join-Path (Resolve-Path scratch) ([guid]::NewGuid().ToString())
python tools/bench/paired.py scratch/before.exe target/release/sensevkoice.exe scratch/nv-cli.jsonl --device NVIDIA --precision fp32 --input scratch/10.wav --verify --pairs 9 --warmup 0 --iterations 4
~~~

模拟冷编译只在两个独立的临时源码副本中操作。在 `vulkan/runtime.rs` 中将 `ash::util::read_spv` 返回的 `words` 声明为可变，紧接读取后加上以下代码，再重新编译。正式构建不包含这段插桩。

~~~rust
if let Ok(stamp) = std::env::var("STAMP") {
    words[2] = stamp.parse()?;
}
~~~

对每个临时 CLI 进程分配新的空缓存目录和不同的十进制 `STAMP`，单次执行 `benchmark --backend vulkan --device NVIDIA --precision fp32 --input scratch/10.wav --warmup 0 --iterations 3 --json`。每种精度运行 6 对，奇偶对调换版本顺序。记录生成器编号和首次计时，核对后端、精度、转写与 token。生成器字段不改变 SPIR-V 指令。不同驱动的缓存键可能不同，使用此方法时应核对实际管线创建时间。
