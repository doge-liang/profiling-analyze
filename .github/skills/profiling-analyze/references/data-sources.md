# 数据来源与入口输入

适用于正式报告、缺失指标核查，以及模型入口、Host、API、Free 的专项分析。先检查已有导出及当前解析器，再决定需要哪些补充数据。本节定义分析方法，不表示所有字段已经接入 CLI。

当前接入情况：`report` / `multi-rank` 自动读取原范围汇总 CSV、`task_time.csv` 和设备元数据；建立已核验调用链的阶段活动视图。入口自动提取目前受已核验 DeepSeek V4 TP=1 源码契约约束，只接受支持的 Cast→Embedding 前缀。KV 参数使用独立源码/算子定义契约，Free 需通过任务覆盖核验；有效 token 与 padding 等运行值仍单独保留缺口。具体产物见 [CLI 入口](../scripts/README.md)。

## 自动阶段与设备覆盖核验

- Host 输入准备：已核验 runner 的 `_prepare_inputs`、`_build_attention_metadata` 以及 proposer 的 `prepare_inputs_padded`。通过 Python 父链归属 execute/sample，同线程取并集并扣除提交 API；不把函数列表当作全部 Host 工作覆盖证明。
- Host 输出返回：沿已验证 Event 对象 epoch 链使用 `get_output`；同步等待与剩余处理时间分列，两者之和等于调用耗时。不包含网络发送和 Detokenizer。
- NPU 阶段规则 v2：沿 Host→Device flow 和已核验 Python 父链，使用具体调用用途归类，保留原 Step / forward 成员。Target 包含已核验主模型 `compute_logits`；Draft 包含 `compute_logits`、Markov embedding/bias、隐藏状态合并及上下文 KV 投影。Draft attention metadata、下一 token 输入整理及已核验输入辅助调用归入 Input Prepare。Sampling/Verify 包含 runner `_sample`、Draft 采样函数及已核验 `_run_merged_draft` 父链中的 Tensor argmax；区间逐项记录 `model_role=target/draft`。新增规则只扩充 NPU 视图，不扩大既有 Host 输入准备指标范围。
- 嵌套阶段由实际 Python 父子链决定更具体的用途，不按最短时间窗猜测；跨角色、无父子关系的重叠候选仍保留冲突。原 forward 跨度与技术指标继续保留，不用 CPU 时间窗截取 NPU 成员。`phase_audit.classification_version`、调用证据和 `unclassified_events` 记录规则版本与剩余缺口。
- 采样可在 Target 与 Draft 路径多次发生。NPU 概览的 Free 位置分界只使用 Target 采样边界，采样活动总量仍包含两种角色；不能把两次采样的首尾包络当作连续采样时间。输出 D2H、宽泛父调用中尚未细分的内联处理及其他 Step 的穿插活动保留说明，不为清空“其他活动”而强行归类。
- `task_time.csv` 按设备身份、Stream/Task ID、类型、起止时间与全部 trace 设备任务核验，允许 1 ns 导出精度差。已核验的 `MEMCPY_ASYNC` 名称可对应 trace 的 `UBDMA` / `SDMA_SQE` 类型；其他未知类型不猜测。重复、缺行、未知类型、多时钟或设备冲突均阻止 Free 成为有效值。
- Free 使用本 Step 唯一归属活动的首尾设备窗口，扣除全导出 stream 活动并集，包括未归属和其他 Step 的活动。控制等待、事件记录/复位、图执行包络不计计算活动。覆盖未通过时仅输出候选间隙；通过后注明“已导出任务口径”，不声称采集覆盖硬件全部活动或等于实测整卡利用率。
- KV 张量当前支持已核验 `KvQuantSparseAttnSharedkv` 的 `ori_kv` / `cmp_kv` 参数位置；保留可选参数空位、逐 Forward 归属和 CSV 行号。只确认消费边界的存储 Shape/Dtype/Format，不以缓存容量推断有效上下文，不推广为 indexer/state 等全部缓存精度。
- 设备元数据保留 `drvVersion`、CANN、核数和频率原始字段及哈希。未确认编码和单位时不转换成发行版本、运行峰值或规格。

产物中的 `phase_samples`、`phase_audit`、`device_coverage`、`device_metadata`、`kv_tensors` 和 `missing_data` 分别记录数值、成员、来源与下一步条件。对应 CSV 为 `phase_samples.csv`、`device_gaps.csv`、`kv_tensors.csv`、`missing_data.csv`。缺项按关联、覆盖、范围、运行值和计数器等原因区分，不全部标为“未采集”。

完整阶段集合以 `supplementary_data.json.phase_samples` 为准（多 rank 为 `ranks[].phase_samples`）；其中包含在设备任务覆盖核验后追加的 Free。概览优先读取该集合，旧 `drilldown.phase_samples` 仅用于兼容没有补充集合的报告，避免读取较早资源视图副本而遗漏后续阶段。

## 来源检查与接入状态

1. 在每个选定 rank 的同次导出中检查相关文件的表头、行数、单位、空值、step/设备标识和小范围样例。根据采集元数据确认 rank 与采集身份，不混用其他运行的 CSV。
2. 记录每个指标的数据粒度：单次调用、算子累计、逐 step、导出范围汇总或请求级。逐 step 数据还要核验其编号与 canonical step 的对应关系；同名列、相同编号或相同配置不能代替关联证据。
3. 检查本次 CLI 是否实际读取该文件，以及 JSON/CSV/HTML 是否使用了对应数据。`inventory` 的轻量盘点范围以实现为准，未列出的文件仍可只读检查；不编造新的 CLI 参数。
4. 将状态区分为“可测且已接入”“已采集但未接入”“关联未确认”“统计范围不匹配”“未采集/字段缺失”。发现匹配规则漏项时指出具体事件或 API。任务包含实现时补齐解析与验收；仅核查或维护 Skill 时说明接入缺口，不声称已补算或更新报告。

补充分析保留来源路径与 SHA256、列名/行定位、原始单位、rank/设备/时钟、筛选范围、关联事件 ID 和公式。CLI 尚未支持的数据可以作为单独的来源核查结果，不能混入正式指标后仍声称由原 CLI 生成。汇总文件不具备范围细分依据时，保留原口径，不按 step 数、调用次数或卡数分摊。

## 算子输入输出签名

前端和数据库原范围证据另见本文末尾的[前端 Trace 与 profiler 数据库](#前端-trace-与-profiler-数据库)。

`kernel_details.csv` 优先读取 `Input Shapes`、`Input Data Types`、`Input Formats`、`Output Shapes`、`Output Data Types`、`Output Formats`，与名称、设备、Stream/Task/Model ID、起始时间和持续时间一起核验。同一 Task ID 可能跨图重放复用，不能只按 Task ID 或行号匹配；时间容差和精度转换需沿用已验证的匹配规则。

签名与对应 kernel 的耗时、调用次数一起展示，按完整变体比较。同名算子可以有不同 Shape；分号分隔的可选输入、空项和 `DT_UNDEFINED` 保留位置与状态，不能压缩后错配参数。标量 Shape 的空表示按导出 schema 解释，不能统一当作缺失。`record_shapes=false` 不足以断言 kernel CSV 也没有签名，须检查实际列值。

## 模型入口张量与 Token 计数

**允许并优先从真实执行的入口算子恢复模型输入。** 无需等到采集文件直接提供名为 `input_ids` 的字段，也不因部分入口参数缺失而隐藏已核实的张量。

1. 根据运行源码识别模型 forward 的参数与实际分支，包括 `input_ids`、`positions`、`inputs_embeds` 或 pipeline 中间张量。Target 与 Draft、Prefill 与 Decode、各次 forward 分别处理。
2. 通过已核验的调用链或图执行成员定位入口算子，结合算子语义区分 token 索引、权重、常量和辅助输入。不能将时间最早的任意 kernel 当作入口，或把入口算子的全部参数都列为网络输入。
3. 与 kernel CSV 唯一匹配后读取 Shape/Dtype/Format。沿 Cast、Copy、Reshape、Embedding 等路径核查参数传递：保留模型边界与算子消费边界的位置，Cast 后的 dtype 不覆盖转换前的模型输入 dtype；Embedding 输出是隐藏状态，权重矩阵不是 token 输入。没有张量地址/ID时，注明源码、调用链和参数语义重建的依据，不将 Shape 相同当作张量身份相同。
4. 按已确认的布局计算 token 位置数。例如 `input_ids[T]` 的执行位置数为 T，`input_ids[B,S]` 为 B×S；`hidden_states[T,H]` 的 T 只有在 token 轴语义与入口关系核实后才能作为 token 计数，不能把隐藏维度 H 乘入。图捕获模板或缓冲区容量不代表本次执行长度，需有本次 replay/调用及有效切片依据。
5. 检查 padding、图捕获尺寸、DP 对齐、投机候选、有效长度和 mask。先展示可精确得到的执行位置数；有效数与 padding 数需要实际有效长度/调度元数据等证据。即使某字段名为 `num_actual_tokens`，也须核对赋值是否仍为 padded 值。测试配置的 Batch×投机步数只能作一致性核查，不能替代实际有效数。

| 数量 | 依据与含义 |
| --- | --- |
| 执行输入 token 位置数 | 已关联入口执行张量及已核实布局，可包含 padding 或投机候选 |
| 有效输入 token 数 | 本次有效长度、mask 或调度记录，需明确是否包含参与验证的投机候选 |
| Padding 数 | 相同输入范围内执行位置数减有效数；缺有效数时保留未知 |
| 请求上下文长度 | 还需请求及 KV Cache 历史长度；Decode 入口长度不代表完整上下文 |
| 实际输出/接受 token 数 | 需要生成或接受结果；不能从入口 Shape、候选数推导 |

每条结果记录 rank、canonical step、模型角色、forward ID、参数名、边界位置、Shape/Dtype/Format、计数公式、来源事件/CSV 行和确认状态。多次 Draft forward 的执行位置可以按明确口径累计为处理工作量，但不能当作唯一请求 token 数。模型输入参数未全部识别时显示“已识别输入 + 剩余缺项”；`workload.network_inputs` 用于已核实的上下文展示，逐 step/forward 变化与证据留在明细中，不将一个样例推广为整次运行。

## Host 算子耗时

`operator_details.csv` 提供 `Host Self Duration(us)` 与 `Host Total Duration(us)`。Self 排除内部子算子，Total 包含子调用；可用于原导出范围的 Host 算子明细与热点。不能把嵌套 Total 直接求和当作墙钟耗时，Self 的跨线程累计也不是端到端时延或 CPU 利用率。

核查是否有时间戳、线程、调用 ID、step 标识或可验证的关联字段。缺少这些字段时，不按 CSV 行序与 trace 事件配对，也不将全采集值均摊到共同有效 step。输入准备、算子下发、输出返回等业务阶段优先结合已有 trace 的父子链、区间与用途归属；不能因 CSV 有 Host 时间就宣称 Tokenizer/Detokenizer 等阶段齐全，也不能因阶段尚未接入就说 Host 数据未采集。先使用现有证据，只有剩余缺口确实阻止目标分析时才提出补采或打点。

## Host API 与下发时间

`api_statistic.csv` 常见字段为 `Level`、`API Name`、`Time(us)`、`Count`、`Avg(us)`、`Min(us)`、`Max(us)`、`Variance`；其他导出版本可能采用不同名称，以实际表头为准。Time 已是累计耗时，不再乘 Count；Avg 与 Time/Count 的对照允许导出舍入误差。

- 分类区分算子/图下发、拷贝、同步等待、事件管理和其他 API。核对实际出现的图执行 API，例如 `aclmdlRIExecuteAsync`；不能因为名称匹配器只支持 `aclmdlExecuteAsync` 就把已有下发记录标为未采集。是否纳入以及对应执行语义需本次源码与调用证据支持，不按名称中含 Execute/Launch 就全部计入。
- API 汇总适合展示原导出范围的次数与累计耗时，并与同范围 trace 去重结果对照。没有时间戳/step 的汇总不能直接切成有效 step，也不能相加不同层级的嵌套 API 后宣称下发总耗时。
- 逐 step 下发时间使用现有 runtime connection、queue/flow、graph 等证据关联主机 API。一个 API 可关联多个设备事件，按原始 API 事件 ID 去重；多个 step 共享且无法唯一归属时单列。线程内取区间并集、跨线程求和，并注明这是线程累计口径。
- 已识别图下发子集可以独立展示，不扩大为全部下发耗时。API 调用持续时间不等于设备执行时间、host→device 排队等待或可消除开销。

## 导出器 Free 与逐 Step Free

`step_trace_time.csv` 优先核查 `Step`、`Computing`、`Communication(Not Overlapped)`、`Overlapped`、`Communication`、`Free`、`Stage`、`Bubble`、`Preparing` 及单位。先读取已导出的 Free，不因报告未显示它就要求重新采集。

只有一行且 Step 为空时，标为“导出器汇总，未提供 step 标识”，确认可用的统计范围；它不能直接代替分析器重建的某个 step 或共同有效 step 集合。即使 Step 非空，也要建立与 canonical step 的映射；不直接复制编号或用总 Free 除以轮数。

导出器 Free 按其版本的计算/通信分类与窗口定义解释。核对重叠扣除、Preparing、Stage 与 Bubble 的关系；不能固定将 Stage 当作完整窗口。融合通算任务可能未被归为独立 Communication，导出值为 0 不证明没有通信。导出器 Free 不直接等价于硬件空闲或可消除等待。

需要报告口径的逐 step NPU Free 时，按[推理流程时间线模型](inference-timeline.md#耗时与-free-的计算)，用已确认设备窗口减去同一设备/时钟内所有已覆盖 stream 的有效任务区间并集。包含模型外活动、拷贝和通信，不能仅用 Target/Draft 成员或单 stream，也不能直接累加相邻 kernel 的间隔。范围一致后再与 CSV 对照；不同窗口、分类或覆盖导致的差异分别记录，不能用常数补齐。只能取得导出汇总时保留该汇总，逐 step Free 标明范围/覆盖缺口。

## 验收与文档依据

- 签名、入口参数和计数能回到具体事件与 CSV 行；重复图重放、输入转换、多模型角色没有混用。
- Host Self/Total、API 汇总/逐 step、导出器 Free/分析器 Free 各用自己的名称、范围和分母。补充 CSV 不改变原 canonical 成员，也不绕过首轮、收尾或跨 rank 筛选。
- 数据存在但解析器未消费、关联不唯一、范围不匹配和数据未采集分别报告；核验缺口不妨碍展示已经确认的子集。

字段定义可参考 [CANN 9.1 Timeline and Summary Data](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_1149.html)。实际文件和对应采集/导出版本优先，不将文档示例列、其他版本字段或本次 case 数值当作通用默认。

## 前端 Trace 与 profiler 数据库

`sources --profile <本次采集目录> --output <新目录>` 独立读取已有补充来源；`report` / `multi-rank` 自动将同样结果接入 `supplementary.capture_sources`、缺项清单和报告补充数据区。无需新硬件假设，不启动模型或重新采集。

发现范围限定为当前 Rank 导出目录、该 Rank 的 `PROF*` / `logs`，以及同一采集父目录中的 AsyncLLM 文件和集群数据库；不向更高层目录搜集其他运行。目录相邻只作为候选来源，不证明请求、时钟或 Step 对齐。

### 前端调用

- 完整流式读取压缩或非压缩 `*.async_llm.*.pt.trace.json[.gz]`，验证到 JSON 尾部。保留 `detokenizer`、`output_processor`、`async_llm`、`core_client`、`input_processor` 模块的 Python 命名调用。
- 每条记录保留文件 SHA256、原始数组索引、PID/TID、原始时间、源码行和 Python 父 ID。根元数据 `baseTimeNanoseconds`、`displayTimeUnit`、trace ID 单列，不悄悄重定位时钟；展示单位不改变 Chrome Trace 的 ts/dur 微秒约定。按模块/函数/线程汇总调用次数、含子调用累计、区间并集、单次均值/极值。
- 不把不同嵌套函数累计相加。`generate` 可能包含协程恢复，调用数不等于请求数；`Detokenizer.update` 次数不等于输出 token 数。当前无参数值及请求关联时，接受数、吞吐、请求级 TPOT、逐 Step Tokenizer/Detokenizer 保持缺失。
- 一个前端文件可能服务多个 Rank。独立来源页按文件内容 SHA256 去重展示；每 Rank 报告重复引用同一来源时禁止相加。前端时间原点可能与 Ascend trace 不同，不能只凭时间接近或顺序配对。

### 数据库与原始文件

- 数据库以只读方式查询真实表/列和行数，保留采集身份、版本、会话范围与 Rank 映射。将数据库 Rank 与 `profiler_info` 核对；冲突时清空数值摘要并报告冲突。
- 对 `TASK_PMU_INFO` 读取原字段、有效/缺失数、原值合计/极值；不赋予未经核验的跨核语义，不将 ratio 合计解释成利用率，也不与 CSV 累加。
- 对 `COMPUTE_TASK_INFO.waitNs` 读取按算子的有效数、累计和最大值；名称虽含 Wait，仍是导出器字段，不能直接称为 Host 等待、通信等待或可消除开销。`TASK` 的设备/stream/类型与起止范围单列，不分配到 canonical Step。
- 专家热点和部署表为空时明确输出“空表 / 0 行”；没有表、表为空、字段缺失、数据库无效分别处理。`ENUM_HCCL_*` 枚举存在不代表采到了 HCCL 字节。遇到有行的专家表保留行和截取标记，再核验统计范围。
- 有非空 WAL 时复制数据库与 WAL 到临时目录读取，核对原文件与日志哈希；不在原始目录 checkpoint、建索引或创建 SHM。回滚日志尚未完成时保留不可用状态。前后源文件、WAL 和候选来源清单变化时拒绝结果。
- MC2 二进制当前仅导出文件大小、SHA256 和 `opaque_raw` 状态；不能从文件大小推通信量。保留通信/内存解析日志告警，用于区分“无采集证据”和“解析未完成”。未经核验的二进制布局不得猜测。

`sources` 输出 `capture_sources.html`、来源索引 `capture_sources.json`，各导出目录有独立编号子目录。正式报告附件位于单 Rank 根目录或多 Rank `ranks/<rank>/`：`capture_sources.json`、`frontend_calls.csv`、`frontend_summary.csv`、`database_tables.csv`、`database_pmu.csv`、`database_task_wait.csv`、`database_task_groups.csv`、`expert_records.csv`、`capture_missing_data.csv`。HTML 和 `summary` 仅嵌入聚合摘要；完整前端事件在附件中。

这些来源不能补造未记录的实际 Batch、有效 token、padding、请求上下文、接受结果、HBM 流量或其他节点的同次记录。已知 Shape/KV 精度继续沿用原入口和 KV 契约，不把新来源盘点当作新的工作量公式。
