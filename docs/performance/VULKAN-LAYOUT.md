# Vulkan FP16 激活布局与中等长度注意力

本轮比较 172a291 和 9884ea7。Windows、Intel RaptorLake-S Mobile Graphics Controller 101.7095 与 RTX 5080 Laptop 621.47，使用[上一轮](VULKAN-AB.md)同一批 WAV 和模型。自动语言、ITN、4 线程，未开启 INT8。各组按旧新新旧串行运行，NVIDIA 10 秒额外按新旧旧新复测。每进程首次推理后预热 3 次，计时 25 次。[原始记录](vulkan-layout.jsonl)按组和版本合并，最近秩分位数，单位 ms。

| 设备 | 秒 | 每版次数 | 推理 P50 旧→新 | 推理 P95 旧→新 | 端到端 P50 旧→新 |
|---|---:|---:|---:|---:|---:|
| Intel | 5 | 50 | 73.650 → 70.130 | 76.094 → 72.002 | 74.572 → 71.186 |
| Intel | 10 | 50 | 135.814 → 127.396 | 142.999 → 133.023 | 137.694 → 129.573 |
| NVIDIA | 5 | 50 | 15.989 → 15.957 | 16.564 → 16.606 | 17.035 → 16.858 |
| NVIDIA | 6 | 50 | 16.680 → 16.775 | 16.901 → 17.206 | 17.933 → 18.241 |
| NVIDIA | 10 | 100 | 22.186 → 21.475 | 22.921 → 22.245 | 25.041 → 23.792 |

## Intel FFN 和 QKV

原布局下，同一子组中读取相邻帧的线程相隔 512 或 2048 个标量。LayerNorm 和 FFN 扩张改为直接按四通道向量跨时间写入，下游线程连续读取。省去独立转置调度，保持原有乘加顺序。首层 560 维输入、量化输入、FP32 和不支持半精度子组的路径继续按行读取。

[10 秒 T=171 图内时间戳](vulkan-layout-ops.json)每版各五次，以下为单项中位数。FFN 扩张从 35.172 降至 31.387 ms，收缩从 32.929 降至 30.875 ms，QKV 从 23.169 降至 21.771 ms。三项中位数之和减少 7.237 ms，代价是两处归一化合计从 1.356 增至 2.158 ms。插入时间戳影响执行，不能将这些差值直接等同于整图加速。试过调整广播次序、每线程双倍输出列和权重分块，均未胜过完整模型基线。

## NVIDIA 10 秒

129–192 帧的 FP16 路径将 QK 改成 8×8 分块，softmax 每个线程最多保存六个分数，归一化后暂存到共享内存。保留原来的归约和 AV 乘加顺序。相同的 10 秒样本推理 P50 降低 3.2%，P95 降低 2.95%。5 秒和 6 秒未经过新分支，6 秒 P50 高 0.095 ms。未锁定桌面负载和时钟，数据不足以外推到其他设备。

## 精度与复测

全部 600 次计时 token 稳定，同设备同输入的新旧首轮 token 一致。另比较 2、5、6、10 秒和 zh、en、ko、ja、yue 共九个 WAV 的未折叠帧 ID，两张卡分别 916 帧全部一致。硬件测试对 Intel 三种投影、NVIDIA 中等长度注意力做逐字节对比。未测大语料集 WER/CER。

~~~powershell
cargo build --release -p sensevkoice-cli
target/release/sensevkoice benchmark --backend vulkan --precision fp16 --device Intel --input scratch/10.wav --warmup 3 --iterations 25 --json
$env:SVK_FRAME_PROFILE='1'
cargo run --release --example frames -- models/sensevoice-small Intel scratch/10.wav
~~~

旧版复测可复制当前 crates/sensevkoice/examples/frames.rs 到基线工作树。分别重定向标准输出和标准错误，可获得帧 ID 与算子时间戳。
