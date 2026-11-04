# 报告中的 PMU 统计

设备报告按 AIC/AIV、流水线分别展示 PMU。使用 `profiling_analyze.pmu_metrics` 的 `pipeline-pmu/2` 口径，正文提供“PMU 计算方法与统计范围”，JSON 保留公式、来源与核验记录。

- 单项时间直接读取 `kernel_details.csv` 的 `*_time(us)`。同一字段可跨选定执行记录累加；模型/层平均值只对含该字段数据的模型/层执行求平均，并显示样本数。不按标称频率重新换算。
- 活动占比按 `Σ(r_j × C_j) / ΣC_j` 汇总。AIC 字段使用 `aic_total_cycles`，AIV 字段使用 `aiv_total_cycles`；不使用 Task Duration、Step 时长或卡数作为替代分母。`r_j` 是导出的 0–1 比例，分子是重建值，因此结果应标注受原始比例舍入影响。
- 比例须为 0–1 内的有限数，对应总周期数须为正整数。任一项不满足条件，整条记录同时排除出该指标的分子、分母。零周期的未活动核心不能算成一个 0% 样本。时间字段的 0 仍是有效采集值。
- “采集有效数据占比”继续显示原始计数，如 `867/873`，按每行时间字段分别计算，不显示百分数。活动占比所用记录数与时间字段覆盖数不同时，在活动占比下方单列其计数。
- Step 范围只纳入完整落在观察窗口内的已匹配设备任务；模型/层范围按原有任务归属选择。不同 Rank 不假定同轮对应，跨范围汇总不得重复计算同一任务。
- 各流水线的时间不相加形成“总访存耗时”，也不与墙钟计算/通信时间并排作为可相加的耗时分解。删除旧四项 MTE 合计及其除以算子累计耗时的百分比，不将其重命名后继续使用。
- 资源热力图使用相应流水线的周期加权活动占比；资源贡献图逐条流水线比较导出时间，AIC MTE2 与 AIV MTE2 分开。贡献占比、流水线活动占比与整卡利用率是不同指标。

更新已有报告时，复用已核验的事件 ID、任务归属和原始 CSV。重算前后核对所有非 PMU 数据及 MFU 不变，同时验证每条流水线的原始时间合计、有效记录数和统计范围未变化。不要只改表头或给旧合计补一句免责声明。

来源：

- [CANN op_summary 字段说明（含 Ascend 950）](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/devaids/Profiling/atlasprofiling_16_0067.html)
- [Ascend PipeUtilization](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md#pipeutilization-execution-time-and-ratios-of-compute-units-and-mtes)
- [Ascend C 核内同步与独立流水](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html)
