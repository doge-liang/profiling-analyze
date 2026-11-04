# 多 rank 分析

从各 rank 的原始 profiling 识别 step，再确认跨 rank 映射、筛选共同有效 step，计算负载。保留原始事件、边界和编号。实现位于 `profiling_analyze` 包，本文件说明输入与统计规则。

## 输入和执行

生成正式报告前执行 [SKILL.md 的四步流程](../SKILL.md#正式报告流程)，集中收集本次 case 的测试条件。已有配置和用户确认直接沿用；缺失 EP/PP 等报告字段先询问，不逐 Rank 重复提问。

先按 [Skill 路径规则](../SKILL.md#定位与执行)将 manifest 和输出路径解析为绝对路径，再在分析器根目录执行。以下 `D:\analysis-output\` 替换为用户结果目录，`D:\analysis-inputs\inputs.json` 替换为本次 manifest：

```powershell
python -m profiling_analyze multi-rank --manifest D:\analysis-inputs\inputs.json --output D:\analysis-output\multi-rank-new
```

`inputs.json` 示例：

```json
{
  "schema_version": 1,
  "run_id": "capture-001",
  "reference_rank": "0",
  "ranks": [
    {"rank_id": "0", "profile": "../capture/card0/ASCEND_PROFILER_OUTPUT"},
    {"rank_id": "1", "profile": "../capture/card1/ASCEND_PROFILER_OUTPUT"}
  ],
  "runtime": {
    "root": "../runtime",
    "script": "../runtime/run.sh",
    "config": "../runtime/model/config.json"
  }
}
```

路径相对于清单文件解析。`runtime` 可省略，提供时三个路径必须齐全，脚本和配置必须位于 root 内；只读解析，不执行。物理 rank ID 使用字符串，根据 `profiler_info` 和并行组元数据校验，不能照抄目录中的 `rank0`。清单至少包含两个不同 rank、不同 trace，调用者须核实来自同次运行；相同配置不能证明同次运行。

可选 `communication_config` 指定统一通信分类配置。`batch_size` 仅接受用户已确认的正整数分析假设。时延统计本身不需要 kernel CSV 或硬件峰值。默认保留完整报告：参考 rank 存在 `kernel_details.csv` 时，复用本次已读取的 trace 和 canonical 归属生成算子、资源、Tracing 等明细，并将其与多 rank 总览合并到主报告。签名和流水明细仍属于参考 rank，算子 Pareto 按多 rank 汇总，四类资源按各 rank 的 CSV 独立计算后汇总；不生成 TPOT。资源估算沿用用户已确认的规格/默认假设，可用清单 `hardware_config` 指定规格文件，确认规则与 `report` 相同。仅需时延和资源统计、不需要参考 rank 算子/流水明细时可设 `reference_details: false`；缺少参考 rank 的 kernel CSV 时允许仅完成时延部分，但页面必须明确提示缺少的明细，不能把它作为完整报告交付。输出目录必须不存在或为空，且不能与输入相同或互相嵌套。

## 独立识别和关联字段

每个 rank 使用原有 canonical step、forward、设备事件归属算法，分别保存 `step_attribution.json` 与 `timing_data.json`。七项时延指标与单 rank 报告共用计算函数。

`alignment_records.json` 保存各 step 的原始事件 ID、主机执行/输出边界、主模型及 draft 同步函数调用与调用链，并保存 `sync_pair`。Python parent ID 只在同一个 pid/tid 内解析，父子时间范围还须一致；父节点缺失或重复时不按时间包含关系补配。draft 同步沿 `sample_tokens` 的已核验 execute→sample 关系归回同一个 step。局部 Python ID、局部 step 序号本身不是跨 rank 的共同标识。

默认自动对齐不要求共同 key 或人工映射。`sync_alignment.py` 检查已审查的 runner/proposer 源码、每轮恰好一次 main 和一次 draft `_sync_metadata_across_dp`、每次唯一的 `distributed_c10d.all_reduce` 子调用及其唯一 wait。缺失、重复或顺序异常保留明确原因，不补配。

`synchronization_contexts.json` 保存 DP 组和主机时钟依据。同一集群导出中的 `RankDeviceMap`、`HostInfo` 必须把所选 rank 和目录绑定到同一主机；各 rank 的 `profiler_info.end_info` 提供 wall/monotonic 锚点，将同步区间换算到共享的主机 monotonic 域。跨主机或缺少上述证据时，需已有经核验的 `clock_mapping` 才能比较区间，否则保留未对齐。记录所用文件哈希；含未 checkpoint WAL 的集群库不用于自动推断。这个换算只服务于主机同步匹配，不改变 NPU 时间戳，也不自动启用跨 rank 最早停止时间筛选。

已核实 trace 字段具有共同迭代编号语义时，在清单配置：

```json
"alignment_fields": {
  "kind": "global_step",
  "namespace": "capture-001",
  "description": "说明该字段的生成位置、跨 rank 共享语义及是否重置",
  "field": "global_iteration",
  "epoch_field": "iteration_epoch"
}
```

`field` 从 canonical execute 事件 args 读取。编号不会重置时可省略 `epoch_field`。编号会重置却没有 epoch 时不能配置为共同唯一标识。

支持 `kind: "collective"`，使用 `group_field`、`sequence_field` 和可选 `epoch_field`，从已归属 step 的 `_sync_metadata_across_dp` / `_run_ar` 事件 args 读取。必须核实通信组标识跨 rank 一致、序列号表示同一次集合通信；当前不猜测其他 profiler schema。字段缺失、空值、布尔值、负数占位值不会生成匹配键。不得仅因为存在名为 `Sequence number` 的字段就启用；值为 -1 时不可用。

## 经复核的显式映射

用户在会话中明确确认对应关系，或提供 MindStudio 等查看器的核验结果后，将实际 rank 内 step ID 写入映射文件，在输入清单配置 `"alignment_mapping": "confirmed_mapping.json"`。会话确认本身可作为映射来源，不额外要求查看器截图。不要再因为缺少共同迭代编号、同步时间差大或未校准跨卡时钟而拒绝该映射，也不要将一次确认扩大到其他采集或未核对的尾部。轮次身份确认不等于跨卡时钟校准。

用户确认“各 rank 前 N 个 step 按顺序一一对应”时，按各 rank 的 `execute_start_ns` 排序，核验每卡至少有 N 个 step，将前 N 个位置逐项展开成 `groups[].rank_steps`。保留实际 canonical ID，不靠 ID 字符串排序；记录确认原意、rank 集合、范围、run ID 和全部 trace digest，`source` 可为 `user_confirmation`。这是落实用户确认，不是按序号自行猜配，无需重复询问每个 step，也不要求这些 step 落在某个固定时间窗口内。

```json
{
  "schema_version": 1,
  "run_id": "capture-001",
  "source": "user_mindstudio_review",
  "description": "用户核对后确认的对应范围及方式",
  "trace_digests": {"0": "本次 rank 0 canonical digest", "1": "本次 rank 1 canonical digest"},
  "groups": [
    {"rank_steps": {"0": "rank0:execute:000", "1": "rank1:execute:000"}},
    {"rank_steps": {"0": "rank0:execute:001", "1": "rank1:execute:001"}}
  ]
}
```

文件绑定本次 `run_id` 和全部所选 rank 的 trace digest。每组显式列出所有参与 rank 的局部 step ID，检查 ID 存在、不重复使用、各 rank 顺序一致；与 trace 共同标识产生矛盾时保留冲突，不能强行覆盖。确认来源和范围写入 `step_alignment.json.mapping_confirmation`，对齐方式为 `reviewed_mapping`；未在文件中列出的 step 仍按自动候选规则处理。不要要求用户重新提供会话中已明确确认的对应关系。

确认对应关系后，再筛选统计范围。首轮、输出边界缺失及采集收尾按下节规则处理；用户明确要求纳入指定收尾轮次时记录范围。

## 对齐规则

- 共同标识生成匹配键，建立 step 映射。一个匹配组包含同一 rank 的多个 step，或任意 rank 对之间的执行顺序倒置，标为 `conflict`。
- 共同标识及已确认映射先按兼容入口处理；其余 step 默认执行同步区间匹配。候选必须属于同一 DP 组和主机时钟域，且 main、draft 两个 AllReduce 区间分别都有正的共同重叠；端点仅接触不算重叠。
- 每个组必须覆盖全部所选 rank、各卡相互唯一，并通过单卡执行顺序一致性检查。多候选为 `ambiguous`；缺少同步、wait、源码/时钟依据或其他卡对应成员为 `unmatched`；顺序倒置为 `conflict`。不选最近者、不按序号配对、不把缺卡尾部凑成完整组。
- 通过这些检查的自动组为 `status: confirmed`、`match_method: sync_all_reduce_intervals`，允许进入后续筛选；审计中的 `identity_quality: source_and_sync_interval_inferred` 保留它来自源码和区间重建，而非 trace 自带全局 step ID。NPU 成员的原有置信度与完整性不提升。
- 旧的结束时间差匹配已移除。`timestamp_candidates: true` 或非空 `sync_tolerance_ns` 会明确报错，不能悄悄回退到旧规则；旧清单中的 `timestamp_candidates: false` 可保留但不影响自动同步匹配。输出 `timestamp_policy: paired_all_reduce_interval_overlap`、`timestamp_tolerance_ns: null`。
- 自动生成的 `aligned_step_id` 仅为映射表主键，不是采集的全局迭代编号。原始 rank 内 step ID 和来源记录始终保留；缺少某个 rank 的映射也保留。

## 有效 step 筛选

正式统计仅纳入 `confirmed`、包含全部所选 rank、各 rank 均有模型成员和主机输出边界的映射组。任一卡首轮时整组排除；采集收尾默认排除，允许用户明确指定轮次的例外。慢 step 不因耗时较长而被剔除。

用户要求某个收尾 step 不排除时，在清单 `include_collection_teardown_steps` 中列出该组的参考 rank canonical step ID，例如 `["rank0:execute:034"]`。只豁免列出轮次的 `collection_teardown` 原因，不解除首轮、缺边界、缺成员或未对齐等限制，不自动推广到其他尾部或其他采集。JSON/CSV 的 `waived_exclusion_reasons` 保留原收尾标记；全部统计使用更新后的同一个集合，不能只改页面数量。

默认按各 rank 自身的 `stop_profile` / profiler `stop` 主机事件确定收尾边界；execute 或输出结束到达该边界的 step 被排除。跨 rank 最早停止时间只有在 `clock_mapping` 含 `status: "validated"`、共同 `domain` 和实际校准 `description` 时才启用；各输入可配置整数 `clock_offset_ns`，转换公式为原始主机时间加 offset。可选 `common_stop_ns` 也必须位于这个已校准的共同主机时钟域。未经校准的主机时间不能与设备绝对时间直接比较。

筛选覆盖已观测调用边界，采集完整性仍需另行确认。设备指标只包含已关联模型成员，主机时间另列。`step_selection.json/csv` 记录各组的纳入状态和排除原因，原始 trace 保持只读。没有共同有效 step 时，正式统计留空。

## 统计和报告

算子名称 Pareto 使用 `rank_operators`，按名称汇总同一共同有效 step 集合，并支持“累计 / 平均”切换。累计为各 rank 的算子累计执行时间之和；平均为该合计除以参与 rank 数，不是每调用或每 step 平均。整个排名使用同一批 rank：任一卡在所选模型范围、任一所选 step 缺少算子样本或 CSV 匹配不完整，则该卡不参与此次排名，显示参与和排除的 rank。仅匹配完整的观测集合中没有某个名称时记 0；缺失不是 0。各卡调用次数可以不同，不按调用序号匹配。蓝条为单名称份额，绿线为按排名累加的份额，二者共用百分比刻度；同一批 rank 下累计和平均只改变时长数值，不改变占比与排序。点击名称查看各 rank 累计时长、调用次数；完整统计表与 CSV 同时提供合计、平均、最大、最小。Shape 签名、资源贡献和流水仍为参考 rank 明细。

已有报告补算算子使用 `python -m profiling_analyze.rank_operators --report <报告目录>`：完整读取各 rank 原始 trace 和 kernel CSV，复用已有匹配规则，核对 trace/config digest 与已确认映射后刷新算子统计。不要用参考 rank 算子乘以卡数，也不要在跨 rank 算子点击操作中无提示地展示参考 rank 的签名值。

Pareto 的层范围提供“总体 / 具体层 / 平均每层 / 层外或未归属”，与“累计 / 每卡平均”独立切换。总体保留全部所选模型算子；具体层分别列出 main、draft 的层。每卡的“平均每层”先合计该模型范围各层同名算子的耗时和调用次数，再除以该范围的层数；MODEL 的分母是 main 与 draft 层数之和。完整但未出现某名称的层仍计入分母，层外算子不参与每层平均。各卡的每层平均值再按原规则求合计、每卡平均、最大、最小；调用次数也可能为小数。界面及 CSV 明确层数、模型范围和参与 rank。

层配置必须来自经核验的运行源码与配置，draft 层数使用实际 dspark 规则，不能直接使用 `num_nextn_predict_layers` 或辅助隐藏状态的目标层编号。层归属在 canonical forward 内按执行顺序重建：每层有 attention 与 MoE 两对 HcPre/HcPost，并核对 attention、dispatch、combine 标记；仅将同一设备时钟中完整包含的算子唯一归属到该层，保留两阶段间的层内算子。跨层同步等待事件不属于算子集合；跨层算子、时钟冲突或缺失边界不会按时长切分、均摊或补零，相应层样本标为不完整。层外/未归属记录单列，校验所有层与层外分区的次数、耗时按名称相加等于总体。缺少层配置时仍提供总体。各 rank 的 `operator_data.json.layers` 保存层定义、边界源事件 ID、forward 校验状态和未归属记录，`rank_operator_layer_statistics.csv` 导出所有层及每层平均。

各 rank 提供 `kernel_details.csv` 时，同时生成逐 step 资源数据。资源估算沿用已确认的硬件规格与公式；与总览一样仅统计共同有效 step。参考 rank 的签名、资源贡献和流水明细仍独立保留，算子 Pareto 使用多 rank 统计。`reference_details: false` 只关闭参考 rank 完整明细，不关闭各 rank 已提供 CSV 的资源计算。

四类资源使用统计表和跨 rank 趋势，实测与估算分成两张表。计算量、逻辑读写量和原生计数器先按卡累计，再统计各卡合计、每卡平均、单卡最大、单卡最小。百分比和速率先在每张卡上按设备侧执行耗时加权（等价于累计分子、分母再相除），再跨卡比较；合计列标“不适用”。缺少任一所选 step 指标的 rank 不参加该项累计比较，趋势显示每点有效 rank。有效 rank 数不表示算子覆盖完整，需同时保留有效/缺失记录及估算覆盖说明。计数器原值求和不解释为墙钟耗时或整卡利用率；HBM 逻辑字节不当作实测总线流量，未提供的 Vector/互联比例不补零。

已有多 rank 报告可执行 `python -m profiling_analyze.rank_resources --report <报告目录>`：重新读取清单中的全部原始 trace 和 kernel CSV，重新建立 canonical 归属并核对原 trace 哈希、digest、配置和映射 step，补算资源后刷新 JSON/HTML。保留现有已复核映射与筛选结果，不依赖旧报告中的资源数值。硬件规格沿用报告中已确认的配置。新分析仍使用 `multi-rank` 入口。

跨 rank 有效 step 为零，只影响跨 rank 统计；不能因此隐藏或清空参考 rank 已有的资源、流水、算子和签名明细。默认交付主目录 `workload_report.html`，沿用[四章模板](../assets/report-template.md)。第二章的总览、四类资源和算子 Pareto 使用跨 rank 数据，参考 rank 的资源与签名明细标明来源；第三章展示所选 Rank / Step 分析，参考 Rank 原始时间线与原始时延明细放在辅助明细中按需展开；第四章展示所选 Rank 的层与算子分析。

总览表先累计每个 rank 在同一批有效 step 上的指标，再计算各卡合计、每卡平均、单卡最大、单卡最小。各卡合计不是多卡任务的墙钟耗时。指标缺失不补零；缺少任一所选 step 指标的 rank 不参与该指标累计比较。

趋势图每个点对应一个已对齐的有效 step，计算该 step 在多 rank 上的平均、最大、最小，并显示有效 rank 数。原始时延曲线可切换 rank，保留全部已识别 step，包括未纳入统计的首轮和尾部。MODEL/main/draft 切换同步影响表格和曲线。

“跨 rank 映射与有效 step 筛选”以泳道图呈现，每个 rank 一行，同一映射组在各 rank 使用同色，不同组使用不同颜色。色块位置和宽度取所选 MODEL/main/draft 的设备执行区间，横轴为原始设备时间戳减去共同起点；不把各 rank 强制排列成等宽列，也不隐含跨卡时钟校准。缺失设备边界不补造色块。未纳入统计的 step 加斜纹，未确认映射加虚线边框；保留首轮和尾部供查看。支持横向缩放、滚动及点击同组高亮，详情显示各 rank 局部 step、耗时、映射状态和排除原因；完整映射表放在可展开区域，CSV 导出仍保留。

主要输出：

| 文件 | 内容 |
| --- | --- |
| `input_manifest.json` | 解析后的输入路径和规则 |
| `synchronization_contexts.json` | 每个 rank 的 DP 组、主机时钟换算、来源哈希与不可用原因；不包含 NPU 时钟校准 |
| `ranks/<rank>/source_manifest.json` | 原始 trace SHA256、canonical digest、采集和并行组元数据、各中间文件哈希 |
| `ranks/<rank>/step_attribution.json` | 完整 canonical 归属与问题记录 |
| `ranks/<rank>/alignment_records.json` | 关联字段、同步调用链和采集停止边界 |
| `ranks/<rank>/resource_data.json` | 完整 trace/CSV 匹配得到的逐 step 资源、计数器、估算覆盖与关联记录 |
| `ranks/<rank>/operator_data.json` | 逐 step、模型范围和名称的算子次数/累计时间、源事件 ID 与完整匹配状态；附层定义、边界及未归属记录 |
| `confirmed_mapping.json` | 经复核的显式映射、确认来源与范围、run ID 和 trace digest；仅在提供映射时生成 |
| `step_alignment.json/csv` | 全部映射、状态和来源记录 |
| `step_selection.json/csv` | 有效 step 集合与排除原因 |
| `rank_statistics.csv` | 跨 rank 总量、平均、最大、最小，单位 ns |
| `rank_trends.csv` | 逐有效 step 的跨 rank 趋势，单位 ns |
| `rank_resources.json`、`rank_resource_statistics.csv`、`rank_resource_trends.csv` | 跨 rank 资源样本、统计表与逐 step 趋势；CSV 单位由 unit 列注明 |
| `rank_operators.json`、`rank_operator_statistics.csv` | 跨 rank 算子样本、同一 rank 集合上的累计/平均/极值与各卡明细；CSV 耗时单位 ns |
| `rank_operator_layer_statistics.csv` | 具体层、平均每层及层外/未归属的跨 rank 统计；`layer_divisor` 标明层数分母，平均每层的时间为 ns/层 |
| `report_data.json`、`workload_report.html` | 离线报告、映射表、筛选结果及全部 rank 原始曲线 |
| `reference/` | 从本次原始输入生成的参考 rank 完整明细及 CSV、timeline、归属文件；主报告复用其章节，链接指向这些配套文件 |
| `validation.json` | 执行状态、各 rank step 数、映射状态计数、有效 step 数及原始文件哈希复核 |

分别检查三个状态：`validation.passed` 表示流程与输入校验通过，`formal_statistics_available` 表示存在正式统计，`reference_details_available` 表示已生成参考 rank 明细。有效 step 为零时，说明映射或筛选缺口，并交付已有明细。

总览区分“对应关系待确认”和“已确认但被筛除”：没有已确认映射且没有冲突时为 `pending`，展示“待对齐”；已有确认但所有共同 step 因首轮、边界或收尾被排除时为 `no_eligible_steps`，展示“未纳入”。`missing_rank` 表示该映射组缺少某张卡的对应 step，不代表该卡没有提供 trace。用户确认映射后，报告应列出确认组数、实际纳入组数及两者差异的筛选原因。

修改算法时运行 `tests.test_multi_rank`、`tests.test_rank_overview`、`tests.test_step_latency`、`tests.test_rank_swimlanes`、`tests.test_rank_resources`、`tests.test_rank_operators` 及完整测试集；至少验证缺失中间 step、重复标识、顺序冲突、模糊时间匹配、停止边界、指标公式一致性和重复执行结果一致性。浏览器还需验证 rank/模型范围切换、映射表完整性及排除规则无法被单 step 选择绕过。泳道图校验各 rank 色块数量、同组同色、真实时间偏移、缺失边界、排除标记、缩放滚动及点击详情。
