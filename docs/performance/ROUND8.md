# 第八轮 · NVIDIA 连续推理的端到端 P95

2026-12-18，Windows x86-64，RTX 5080 Laptop GPU，驱动 621.47，Vulkan FP16，4 个 CPU 工作线程。旧版为 882e778，新推理路径为 46b4596。另在 5892704 为 CLI 增加预热计时和预热 token 检查。5 秒中文 PCM16 WAV 的 SHA-256 前缀为 `6d71989912c9`。每次都读文件、提取特征、执行模型、等待 GPU 回读并解码合并。复用同一个 Recognizer，串行请求，无结果缓存。加载、首轮和指定的预热次数另计，保留全部测量样本。

## 配对测试

每组按 AB、BA、AB 顺序运行，每次启动独立进程。以下分位数均为端到端耗时，单位 ms，按最近秩计算。最差窗口为各进程内所有连续 200 次请求的最高 P95，不跨进程拼接。

| 每进程预热 / 测量 | 版本 | 合并 P50 | P95 | P99 | 最差窗口 P95 | 低于 20 ms |
|---|---|---:|---:|---:|---:|---:|
| [10 / 1200](nvidia/paired8-batch.jsonl) | 旧 | 10.931 | 12.449 | 30.368 | 32.704 | 3490/3600 |
| 10 / 1200 | 新 | 9.471 | 11.726 | 27.022 | 30.515 | 3539/3600 |
| [650 / 500](nvidia/paired8-ready.jsonl) | 旧 | 10.980 | 11.954 | 12.885 | 12.947 | 1500/1500 |
| 650 / 500 | 新 | 9.457 | 10.111 | 10.548 | 10.256 | 1500/1500 |

仅预热 10 次时，新版三个进程的 P95 分别为 12.520、11.236、10.464 ms。但有两个进程在第 378、390 次测量附近开始出现一段慢请求，最慢单次 45.030 ms。**短预热未通过逐窗口检查。** 充分预热后，新旧版本都通过，合并 P95 降低 15.4%。新版三个进程 P95 为 10.099、10.180、10.084 ms，最大单次 11.290 ms。

## 常驻服务

[最终单进程连续 3000 次](nvidia/sustain8-ready.json)全部低于 20 ms。端到端 P50 为 9.356 ms，P95 为 9.884 ms，P99 为 10.251 ms，最大 11.184 ms。2801 个连续 200 次窗口中最高 P95 为 10.116 ms。模型加载 917.57 ms，首次推理端到端 31.63 ms，650 次预热另耗 6831.35 ms，合计约 7.78 秒。预热和实测均无 token 变化，未回退。

若服务能承担启动成本，可以在同一识别器上先执行代表性请求，再开始接收流量。650 次是根据本机观察选择的复测条件，未修改库或 CLI 的默认预热策略。重启进程会重新经历启动阶段。未锁定 GPU 频率，未更改电源设置，未测试其他显卡或显卡被其他任务占满时的表现。

## 实现与验证

- [音频前端](../../crates/sensevkoice-audio/src/features.rs)交错计算 8 帧均值，保持每帧求和顺序，尾部逐帧处理。分组、串行和并行特征对照以及参考音频测试通过。
- [注意力](../../crates/sensevkoice-model/src/fast/av_nv.wgsl)展开不足 8 个键的尾部读操作，保持 FMA 顺序。GPU 对照覆盖 1–8、17、87、128、129、257 帧，逐元素一致。512 列单 warp 投影在两对测试中均变慢，已回退。
- [编码器](../../crates/sensevkoice-model/src/fast/mod.rs)在支持 32 线程子组的 NVIDIA FP16 短序列路径上，每 32 个算子提交一次，让 GPU 与 CPU 录制后续命令重叠。在同一队列内依序执行，保持计划锁，最终只回读一次帧 ID。超过 128 帧的输入沿用原提交方式。
- 中、英、日、韩、粤各用自动和指定语言测试，加一条 35 秒音频，共 11 组的 token、文本、语言、情绪和事件与旧版一致。[五语样本的 10 组 CPU 与 GPU 对照](nvidia/accuracy8.jsonl)也全部通过。中、韩各 212 个张量的误差统计与上一轮逐行一致，帧预测匹配 98/98 和 81/81。未评估大规模语料字错率。
- 分批提交前的[四对 500 次](nvidia/paired8.jsonl)和[单进程 3000 次](nvidia/sustain8.json)用于定位问题。后者只有 38 次超过 20 ms，集中在第 301–400 次内。该轮同时采集[整卡计数器](nvidia/gpu8.csv)，长测中另有诊断构建。分段计时显示延迟增量主要出现在提交后等待结果的阶段，无法据此确定具体驱动或硬件原因。

## 复现

将旧版 Release CLI 保存为 `scratch/before8.exe`。以下命令要求模型和依赖已就绪，配对脚本要求输出路径尚不存在。第一组使用短预热，逐窗口检查可能返回非零。

~~~sh
cargo build --release -p sensevkoice-cli
python tools/bench/fixtures.py
python tools/bench/paired.py scratch/before8.exe target/release/sensevkoice.exe scratch/short.jsonl --pairs 3 --warmup 10 --iterations 1200 --verify
python tools/bench/check_nv5.py scratch/short.jsonl --iterations 1200 --window 200
python tools/bench/paired.py scratch/before8.exe target/release/sensevkoice.exe scratch/ready.jsonl --pairs 3 --warmup 650 --iterations 500 --verify
target/release/sensevkoice.exe benchmark --backend vulkan --device NVIDIA --precision fp16 --input scratch/5.wav --warmup 650 --iterations 3000 --json > scratch/long8.json
python tools/bench/check_nv5.py scratch/ready.jsonl --iterations 500 --window 200 --sustained scratch/long8.json
python -X utf8 tests/multilingual.py --device NVIDIA --verify
cargo test --release -p sensevkoice-audio -p sensevkoice-model --lib
cargo test --release -p sensevkoice-model --lib nvidia_ -- --ignored --test-threads=1
~~~
