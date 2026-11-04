# 用公式估算 FLOPs 与 MFU

没有硬件 FLOPs 计数器不等于 MFU 不可计算。已有算子 input/output Shape、Dtype、语义、耗时与对应峰值时，先完成可计算部分并展示公式、范围和覆盖率；不要把全部算子固定显示为“未测量”。

## 公式与口径

- 一次乘加计 2 FLOPs。矩阵乘为 `2MNK`，批量矩阵乘为 `2BMNK`，分组矩阵为 `2Σ(MgNgKg)`。
- 同一精度：`MFU_est = ΣF / (P × T)`。多精度采用 `Σ(Fi / Pi) / T`，标明这是按各精度峰值归一化的利用率估算；Pi 使用单 NPU 对应计算单元的峰值。TFLOPS 换成 FLOP/ns 时乘 1000。
- 计算精度由输入与算子实现决定；FP8 输入、BF16 输出的量化 MatMul 不按 BF16 峰值归一化。FP32 存储类型不能单独证明是否使用 TF32，未知执行模式时保留 FLOPs，并将利用率标为峰值待定。不用 Vector FP32 峰值替代 Cube 峰值。
- 算子利用率使用同一算子的累计耗时；模型/层/周期使用各自的设备观察时间，含该范围内的间隙及通信。先累加分子与分母，再求比值，不能平均或相加百分比。跨 Rank 使用各自工作量与时间，不额外再乘卡数，也不据此声称已经同轮对齐。
- 执行 Shape 可能含 padding。按执行 Shape 估算时明确这一口径；只有有效工作量与模型范围完整时才称完整模型 MFU。矩阵子集标为“MFU 估算（矩阵部分）”，列出已识别矩阵 Kernel 与全部模型 Kernel 的耗时覆盖率，不能把 Kernel 时间覆盖率称为 FLOPs 覆盖率。

## 避免容量冒充工作量，同时使用可核验的模型假设

`GroupedMatmulWeightNz` 的输入/输出可能按最大容量分配，实际行数受 `group_list` 或 mask 限制。不能直接把全部容量行当成有效 M。可从已确认模型、并行、路由方法和运行源码构造显式估算场景，无需把所有动态值都重新采集；前提和不确定性必须随结果显示。

当前可选 DSpark 场景使用审查过的 force-EPLB 轮转分配代码：DP=EP=TopK、TP=PP=1、专家连续分片、无冗余/动态重排，并沿用本次每 DP 满 Batch 测算假设。两端分别采用 `B×q` 个有效位置与全部图执行位置，得到每 Rank 的 `M_eff = DP×token_positions`。这两个场景不是真实值置信区间；不能据此声称采到了 mask 或逐专家计数。

A8W4 的对应参考实现将 W4 展开为与输入相同的 8-bit 类型送入 Cube，当前场景按 FP8 Cube 峰值归一化。来源哈希及条件写入 `mfu_context`；源码不匹配时禁用该场景，但普通矩阵 Shape 估算继续。其他混合精度实现不得自动套用此映射。

Attention 需要有效 KV 长度/稀疏参与量，KV 缓存容量不是上下文长度；融合算子内部运算尚未展开时保留覆盖缺口。不为清空缺项把它们当零，也不阻止已有 MatMul 结果展示。

## 现有实现与已有报告更新

设备模板生成时自动估算受支持的普通 MatMul、量化 MatMul 和转置 Batch MatMul。已有设备报告可运行：

```powershell
python -m profiling_analyze estimate-mfu --input D:/work/outputs/reports/case-a
```

需要当前受支持的模型配置场景时，同时传本次确认的运行源码和实际启动脚本；脚本只读，不执行：

```powershell
python -m profiling_analyze estimate-mfu --input D:/work/outputs/reports/case-a --runtime-root D:/runtime/code/10t --runtime-script D:/runtime/run.sh
```

该命令消费已核验的设备报告签名、调用统计和周期窗口，原地增加估算字段与显示，输出 `mfu_estimates.json`、`mfu_validation.json`。它不重新识别 Step，不改变原事件归属或实测耗时。普通矩阵规则不以 Python 调用栈、PMU 或某一模型旧源码哈希为共同前提。其他报告 schema 需接入对应消费者后才能宣称支持。

更新后检查：FP8 输入峰值选择、转置维度、FMA 计数、缺峰值保留 FLOPs、模型与层视图不重复累计、筛选后的分母、来源与场景声明，以及原数值/成员哈希不变。页面、附件和分享包同步更新；只做公式补算不启动整套测试条件问卷。

参考：[PaLM 的 MFU 定义](https://arxiv.org/html/2204.02311v5#S4.SS1)、[PyTorch MatMul 形状语义](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html)。本工具的矩阵部分与混合精度估算须按上述范围说明，不能冒充论文中完整模型的有效工作量口径。
