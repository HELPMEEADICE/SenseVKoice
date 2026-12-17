# 验收记录

原生 Rust 与 Vulkan 版本见[2026 年 12 月 18 日验收报告](performance/native/RESULTS.md)。以下保留历史记录。

2026-12-16，Windows x86-64，Intel Core i9-14900HX，MSYS2 UCRT64 Rust 1.100.0 stable。

## Intel 子组与常驻推理

ffn 负责子组投影与累加实验，memory 负责协作矩阵核查和权重排布测量，resident 负责直接消费隐藏状态的归一化、CTC 与两级归约。主工程集成注意力优化、精度策略、单次提交、回归测试和交替基准。详见[实测](performance/ROUND3.md)。

## Vulkan 初次优化

profile 负责原始逐算子测量，intel 负责分块投影和微基准，nvidia 负责设备共享与预打包。我在主工程集成整网 WGSL、Intel CTC、按厂商选择分块及真实模型回归。详见[复测](performance/OPTIMIZATION.md)。

## 分工与集成

| 负责人 | 已集成工作 |
|---|---|
| model_engineer | 917 张量转换、70 个 SANM 块、CTC 投影、PyTorch 导出和逐层对齐 |
| audio_engineer | 音频、重采样、特征、低能量边界分段、VAD 接口、词表和标签解码 |
| vulkan_engineer | WGPU Vulkan 设备枚举与绑定、精度能力、同步 GEMM 与 WDDM 采样 |
| 主 Agent | 工作区、接口、引擎、CLI、绑定、CI、基准、逐张量加载、韩语溢出修复、最终验收 |

## 已验证

- 本地 Git 独立仓库。Cargo.lock 固定依赖。仓库不包含模型、音频、编译产物或虚拟环境。
- Rust CPU 和 Intel、NVIDIA Vulkan FP32/混合 FP16 均可通过真实权重识别 WAV 文件。复用模型并在设备端计算最终类别 ID。
- 35 秒重复音频通过分段和合并路径，边界处可见断句偏差。benchmark --all-devices 单进程复测五种配置均返回实际设备与一致文本。
- [多语言与逐层对齐](ACCURACY.md)、[内存采样](performance/MEMORY.md)和[端到端对比](BENCHMARK.md)。
- C ABI 通过 ctypes 加载 DLL，PyO3 通过 CPython 3.11 加载重命名的扩展模块。两者在真实中文 WAV 上得到相同文本和 NVIDIA Vulkan FP32 标记。
- cargo fmt --all --check、cargo check --workspace、cargo clippy --workspace --all-targets、cargo test --workspace、cargo build --release 全部通过。常规 17 项测试通过。独立执行 6 项依赖本地资源的测试也通过，覆盖实际音频对齐、词表、参考 logits、CPU 回退、CTC 归约和双 GPU 变长模型复用。后续 FP16 修复额外通过中韩逐层复测。
- Windows GNU 上修复了 MinGW 丢弃注册表的链接问题。机器上 rustup 默认指向缺少链接器的 MSVC。验收时将 RUSTUP_TOOLCHAIN 指向当前 MSYS2 UCRT64 工具链以保证 Clippy 与 Cargo 一致。没有更改系统默认工具链。

## 已实现，仍需实机验证

Linux 和 Windows MSVC 构建、AMD Vulkan、缺乏 shader-f16 的硬件、真实设备丢失后的恢复、并发高负载、多小时音频与第三方 VAD。CI 配置已提交，未远程执行。

## 限制和未实现事项

- 参考工程中指定的 .cache/svbench 不存在。使用公开 Sherpa INT8 和官方音频重建对照，无法直接复现历史角色录音结果。
- 无人工标注测试集，未测 CER/WER。冷启动包含驱动和着色器工作，无法分离可靠的 shader 编译时间。未测长时空闲 GPU 占用。
- 没有原生 INT8、流式推理、自训练 VAD、跨录音批处理或应用管理的持久化管线缓存。性能目标须按单独数据表判断。
- 绑定提供文件转写。C 接口为单次调用，复用场景优先使用 Rust 或 PyO3。

## 混合精度与尾延迟

已集成 Intel INT8 混合投影、FFN 循环展开、子组注意力和顺序样本统计。5 秒稳定低于 65 ms 仍未实现。见[第四轮实测](performance/ROUND4.md)。
