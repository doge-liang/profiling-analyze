# profiling-analyze

本地 Ascend profiling 分析工具与 Agent Skill。

## 减层、TopK 与 EP 外推报告

使用调用者指定的 [ascend-ep-extrapolator](https://github.com/hanyu-ux/ascend-ep-extrapolator) 本地归档脚本解析原始 kernel CSV，以其 schema 2 JSON 生成报告式交互 HTML。外推引擎通过 `--engine-root` 指定，报告实现与 KaTeX 随本工具分发。

```powershell
python -m profiling_analyze ep-extrapolate --cases D:/work/inputs/cases.json --engine-root D:/work/tools/ascend-ep-extrapolator --output D:/work/outputs/reports/ep-run --workers 1
python -m profiling_analyze ep-report --input D:/work/outputs/reports/ep-run/native/model_architecture_report.json --output D:/work/outputs/reports/ep-redraw
```

原始分析产物写入 `ep-run/native/`，专题入口为 `ep-run/report/workload_report.html`，命令和脚本哈希写入 `analysis_provenance.json`，运行日志写入 `analysis.log`。重绘入口直接读取已有 JSON。专题支持独立的 GMM / D/C 方法、EP 组节点、主层数、TopK、目标 DP 与物理卡参数，并保留全部层、阶段、算子及来源明细。方法二按归档实现支持 EP16→EP128，缺失参考或超出范围时展示不可用原因。源8主＋3草稿的契约、配置、方法名称、比较口径和验收见[外推工作流](.github/skills/profiling-analyze/references/ep-extrapolation.md)。

## MFU 公式估算

`python -m profiling_analyze estimate-mfu --input <已有设备报告目录>` 从已核验 Shape/Dtype、调用统计和耗时补充 FLOPs 与 MFU 估算，不依赖 FLOPs 计数器。可选 `--runtime-root <本次源码>`、`--runtime-script <本次启动脚本>` 支持源码匹配的 DSpark force-EPLB 配置场景。输出算子、层、模型和周期的估算及覆盖率，原数值/成员保持不变；详情见 [MFU 估算规则](.github/skills/profiling-analyze/references/mfu-estimation.md)。

## 导出可分享报告

单组 HTML / ZIP 优先沿用 profiling 压缩包主体，例如 `10t_e224_dp16_ep16_bs4_s7_api1_decode_1101.html/.zip`。来源可由 `case.profiling_archive` / `case.source_archive` 声明，已按源包命名的 `case.name` 可直接复用。保留 S，超长名称缩短前缀并加短哈希，含扩展名控制在64字符内。完整测试信息保留在网页标题和配置中。包内顶层直接放 HTML、`assets/`、`data/` 和附件，避免解压时重复嵌套长目录。

```powershell
python -m profiling_analyze export --input D:/reports/case-a --output D:/deliverables/Model_decode_BS4_Ascend-950DT_profiling_20261101_183117.zip
python -m profiling_analyze export --input D:/reports/case-b --output D:/deliverables/Model_decode_BS8_Ascend-950DT_profiling_20261101_191034.zip
```

每份报告独立导出一个 ZIP，解压后直接打开对应的命名 HTML，无需统一入口。包含打开说明、页面依赖及核验附件。默认 `--mode share`；`--mode full` 归档报告目录全部文件。验证本地链接、动态 Rank 数据、ZIP CRC 和文件哈希，成功后生成同名 `.validation.json`。输入只读，输出不能位于输入目录内或覆盖已有文件。完整流程见[分享包交付规则](.github/skills/profiling-analyze/references/delivery.md#正式报告的分享包导出)。

## 设备结构报告（缺少 Host Python 调用链）

`deepseek_v4_dspark_graph_v2` 适配已确认的 Target graph / Draft graph、TP1 / PP1 配置。manifest 的 `adapter` 使用该值；仍通过 `device-report` 生成报告。该分支按 Model Runner V2 的 DSpark 查询图、逐层程序、Embedding/词表签名、独立图启动及串行提交关系重建本地周期，保留图外 context KV、图内 logits / Markov / 选词阶段。规则和审查源码哈希见 `configs/device-dspark-graph-v2.json`；未知编译器二进制、未匹配程序和无共同身份的跨 Rank 周期保持未确认。不能把 Draft graph 改写为 eager 以套用旧适配器。

`python -m profiling_analyze device-report --manifest <输入清单> --output <新目录>` 从原始 trace/CSV 生成四章设备报告。当前显式适配 DeepSeek V4 + DSpark、TP=1、Target graph、Draft eager；模型实际层数来自调用者确认配置，源码须匹配审查契约。清单格式见 [设备报告 CLI](.github/skills/profiling-analyze/scripts/README.md#设备结构报告)。

设备报告区分模型主体 forward 与完整模型阶段。DSpark 的 Target 特征融合和 context KV 预计算计入 Draft 模型执行；输入与 Attention 元数据准备计入 Input Prepare；投机校验、选词及结果复制计入 Sampling / Verify。`configs/device-dspark-stages-v1.json` 校验源码、有序算子程序及张量签名，跨 Stream 复制另验生产者和 Task ID 事件链。`ranks/<rank>/stage_classification.json` 保存逐周期匹配结果、分类计数和未归属事件；不匹配的程序仍保留原始事件。阶段合并先取区间并集，forward 起止不因新增子阶段改变。

生成独立设备周期身份、模型/层/阶段成员、全任务与未归属明细，以及逐 Rank/周期交互时间线和算子变体排名。默认周期均值排除首周期；全导出指标仍包含全部任务。没有共同迭代身份和时钟依据时不合并跨 Rank 同轮，不把设备周期伪造为 CPU Step。资源比例和业务缺项保持为空；旧 `report`/`multi-rank` 入口仍沿用各自的 CPU 关联契约。

本地 Device 身份通过 `RANK_DEVICE_MAP` 解析，支持 global Rank 与 local Device 不同的多机采集；缺映射保持未验证。缺链诊断的队列查询使用保留重叠歧义的区间索引。

输出位置以调用前的用户工作目录为基准：用户未指定时，在该目录的 `outputs/reports/` 下新建任务目录，切换到分析器目录前解析为绝对路径。报告、缓存及生成的配置不默认写进 Skill 安装目录或分析器源码目录。以下 `D:\analysis-output\` 是用户结果目录的示例，请替换为实际绝对路径；输入和 manifest 路径同样在切换目录前解析。已有历史结果不自动移动或删除。

## 已有补充来源

```powershell
python -m profiling_analyze sources --profile D:\data\capture --output D:\analysis-output\capture-sources-new
```

读取当前采集目录的 AsyncLLM trace、profiler/集群数据库、MC2 原始文件清单和解析告警，生成独立 `capture_sources.html`、来源索引与 CSV。前端命名调用保留进程窗口，PMU 与 `waitNs` 保留数据库原导出范围；不按 Step 均摊、不从调用数推 token 数。共享前端来源仅展示一次，空表和未采集分开。

正式 `report` / `multi-rank` 自动接入同样证据，在补充数据区展示，明细进入 `capture_sources.json`、`frontend_calls.csv`、`frontend_summary.csv`、`database_tables.csv`、`database_pmu.csv`、`database_task_wait.csv`、`database_task_groups.csv`、`expert_records.csv`、`capture_missing_data.csv`。数据库携带 WAL 时读取临时副本，并校验原数据库与 WAL 哈希；原输入不改写。

当前 MC2 二进制只盘点来源，未核验格式时不推导通信字节。实际有效 token、padding、接受数、HBM 流量和另一节点记录缺失时仍保留缺口。详细规则见 [数据来源说明](.github/skills/profiling-analyze/references/data-sources.md#前端-trace-与-profiler-数据库)。

## 分析速度与导出选项

`multi-rank` 默认同时处理 2 个 Rank。`--workers 1` 使用串行；内存与磁盘吞吐允许时可测试 `--workers 4`。
每个子进程独立打开 trace 索引、写入自己的 Rank 目录，主进程按 manifest 顺序汇总。
不要同时向同一个输出目录运行多个分析任务。每次运行使用新的输出目录，复用同一个 `--cache-dir`。

```powershell
python -m profiling_analyze multi-rank --manifest .\inputs.json --output D:\analysis-output\new-report --cache-dir D:\analysis-output\.profiling-cache --workers 2
```

同一次 Rank 分析只做一次全量模型校验，复用事件分类、Step 分组、kernel CSV 匹配、资源估算和下钻。
存在 kernel CSV 时，跳过随后会被资源明细覆盖的时序下钻；参考卡完整报告复用上述中间结果。
摘要与设备覆盖在同一遍 trace 扫描中校验。Step、事件和层分组用于减少重复筛选，统计定义不变。
这些复用只在单次调用中生效；原始 trace 与 kernel CSV 的变更检查仍保留，外部关联文件仍需完整校验。

`report` 和 `multi-rank` 都支持以下可选开关，默认仍导出全部附件：

| 开关 | 省略内容 |
| --- | --- |
| `--no-timeline` | 独立时间线 HTML、Trace Event JSON 及该时间线目录内的附件 |
| `--no-association-details` | 完整报告的 `associations/` 目录 |
| `--no-detail-csv` | 完整报告的 kernel、view、operator、signature、hotspot CSV |

这些开关不改变 `report_data.json` 中的统计与审计数据，也不关闭 HTML 内的 Step / 层执行流。
多 Rank 模式中，它们只控制参考卡完整报告的附件；各 Rank 的 canonical 关联 JSON、跨 Rank 汇总及其 CSV 保留。
已省略附件的链接会从报告中移除。

```powershell
python -m profiling_analyze multi-rank --manifest .\inputs.json --output D:\analysis-output\compact-report --workers 2 --no-timeline --no-association-details --no-detail-csv
```

manifest 可配置 `workers`（正整数，默认 2）和 `export_timeline`、`export_association_details`、`export_detail_csv`（布尔值，默认 `true`）。
命令行显式设置优先于 manifest。`reference_details: false` 则跳过整个参考卡完整报告，仍保留所有 Rank 的时序、资源和算子分析。

成功运行后，根目录 `performance.json` 记录总耗时、实际 worker 数和逐 Rank 耗时，各 Rank 目录也保存自己的 `performance.json`。
逐 Rank 耗时包括索引打开和输入校验，并行时不能相加作为墙钟耗时。
`benchmarks/benchmark_preparation.py` 可对同一真实 trace 比较独立准备与共享上下文的耗时，并验证完整时序/资源结果摘要一致；它不测量关联构建、导出或多进程提速。

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\benchmarks\benchmark_preparation.py --profile <ASCEND_PROFILER_OUTPUT> --associations <step_attribution.json> --cache-dir D:\analysis-output\.profiling-cache --output D:\analysis-output\benchmark-new.json
```

## 报告文案约定

- 先写指标、数值和统计范围。说明直接给出定义、计算方法或缺少的数据，删去开场白、强调词和重复提醒。
- 表格使用短列名。测试条件表使用“说明”；公式和来源放在对应指标旁，详细记录放在展开项。
- 配置值、分析假设、实测值分别标注。缺少配置写“未提供”，缺少测量写“未测量”，已确认不适用的项目写“不适用”。阶段缺失时保留名称和虚线色块，耗时留空。
- 保留单位、分母、有效样本数和时钟条件。说明覆盖范围时写清对象，例如“覆盖已关联设备事件”；需要额外证据时写清数据名称。
- 保留采集文件中的算子名、字段名和 ID。修改文案时检查图表筛选、统计值和导出内容，避免改动计算规则。

## 报告结构与静态模型配置

报告固定四个主章节：部署与测试条件、整体耗时总览、Rank / Step 分析、模型层与算子分析。硬件与运行参数归入测试条件，整体资源与核验明细归入总览，参考 Rank 时间线归入 Step 分析。跨 Rank 算子比较与单 Rank 算子分析统一放在第四章。

总览的 NPU 图沿用 Tracing，每个阶段一行，Free 仅一行并在同一横轴上分段，示意 Target 前、Target 内、采样前后、Draft 内和收尾等位置，不使用堆叠图或为每类 Free 单独占行。阶段行可包含多个活动分段，模型阶段虚线框包含内部 Free；悬停或点击 Free 分段查看所属位置。位置分类来自同一 NPU 时钟内已关联阶段的首尾边界；时间条按均值累计位置绘制，短条使用避让后的引线标注。每个位置内的零散区间合并展示，不表示某次连续执行或全部空闲都发生在阶段末尾。各阶段活动取并集，阶段重叠只计一次并单列，其他已观测活动保留；Free 分段之和与同范围原值一致。只有完整覆盖所选 Step 的 Rank 参与该图；缺少边界、时钟不一致或顺序不支持时，在同一张 NPU 图中保留阶段总量并说明无法拆分。单个 Step 的真实时间位置仍在第三章展示。

NPU 阶段规则 v2 补充已核验的 Target/Draft logits、Draft 模型准备计算、输入元数据和 Draft 采样调用。角色与具体用途通过源码、Python 父链和设备 flow 确认，区间记录 Target/Draft 角色；不会改动 canonical Step / forward 归属或扩大既有 Host 输入准备指标。Sampling/Verify 汇总两种角色的活动，Free 位置分界仅用 Target 采样边界。剩余内联处理、输出回传和跨 Step 活动继续保留；规则及缺口见[数据来源与入口输入](.github/skills/profiling-analyze/references/data-sources.md#自动阶段与设备覆盖核验)。

[报告模板](.github/skills/profiling-analyze/assets/report-template.md)与[报告契约](.github/skills/profiling-analyze/references/workload-report.md)沿用这四章。撰写分析结论时，将已验证观测、瓶颈候选与后续实验放在总览的小节内；数据质量、统计口径、复现与验收记录放在总览的展开明细中。逐 Step 阶段、模型定位与关联证据归入第三章，逐层统计、层内执行流和算子图表归入第四章。模板要求补写的结论不等于 HTML 已自动生成诊断；候选诊断需另行运行 `diagnose` 并核对证据。

顶部只保留章节导航，各章节独立选择范围，不提供复制或沿用其他章节选择的按钮。测试条件无筛选。总览按本章 Step 范围汇总各 Rank。Rank / Step 分析自行选择 Rank、Step 范围和模型，表格、时延曲线、选中 Step 的执行流同步更新；阶段与 DP 同步明细跟随本章选中的 Rank 和单个 Step。模型层与算子分析自行选择 Rank、Step、模型和层，三类算子图共用这些条件。每章标题下显示当前范围，URL 分别保存各章选择。

同节的折叠明细共用本节 Step 范围，不再逐图重复设置。完整事件时间线目前来自参考 Rank；选中其他 Rank 时显示该 Rank 已保存的执行流，并注明完整时间线缺失，避免展示错卡数据。

各 Rank 可独立选择 Step，模型层页可切换 Target / Draft、Step 范围、层与真实调用，也可选择“整体模型（含层外算子）”。“层”列固定宽度并支持横向滚动。算子资源支持热力表格与排序条形图切换，共用筛选和数据；点击任一算子在统一详情中查看完整签名、调用统计、源事件样例、计数器及估算。完整记录保留 CSV 入口。同名不同签名保留独立条目，切换 Rank、Step、模型或层后清除旧签名选择。非参考 Rank 若仅保存了整体算子耗时，则资源指标显示缺失，不借用参考 Rank 的计数器。跨 Rank 比较自行选择共同 Step、模型、层范围及累计／每卡平均，不随第二章的筛选变化。

逐层统计分别提供每 Step 平均贡献与每次调用平均跨度；未完整覆盖所选 Step 时，不填写每 Step 均值。

总览表和趋势图固定使用两组业务名称：Host 侧耗时（Tokenizer、输入准备、算子下发、输出返回、Detokenizer），NPU侧耗时统计（Target 模型执行时间、Draft 模型执行时间、Sampling/Verify 时间、Input Prepare 时间、Free 时间）。旧版 MODEL、设备活动、通信和间隙指标保留在折叠的技术明细中。

阶段记录使用各 Rank 的 canonical Step 归属及同一批有效 Step。Target / Draft 尚无独立阶段记录时，使用各自已关联 forward 的设备执行区间，并注明包含内部间隙；已分解阶段与旧 forward 区间分开统计。Tokenizer / Detokenizer 的请求级记录不按 Step 数均摊。Free 需要完整设备任务覆盖核验，不能将旧版内部间隙更名后填入。其他缺测阶段保留名称、数值留空。

`report` 支持独立提供静态模型 JSON，不要求它位于运行源码目录，也不要求存在模型权重。用于 dummy load 的 benchmark 应记录实际采用的模型结构、加载方式与网络输入：

```powershell
python -m profiling_analyze report --profile D:\data\ASCEND_PROFILER_OUTPUT --model-config D:\benchmark\config.json --test-conditions .\configs\my-test-conditions.json --output D:\analysis-output\reports\new-report
```

从 [测试条件模板](configs/test-conditions.example.json) 复制一份填写。`models.target` 可直接嵌入模型配置，或保持空对象并使用 `--model-config`；两处非空且冲突时拒绝输入。`models.draft` 可嵌入 Draft 配置。`case.load_mode` 支持 `dummy`、`weights`、`unknown`；其他分组记录部署、硬件、软件、负载、投机、执行与采集配置。网络输入放在 `workload.network_inputs`，例如 `[{"name":"input_ids","shape":[4,8],"dtype":"int64"}]`；这是填写格式示例，不是默认测量值。

多 Rank manifest 同样支持 `test_conditions` 和 `model_config` 路径，相对路径基于 manifest 所在目录解析。配置来源及 SHA256 保存在 `test_conditions.json` / `report_data.json`；用户配置与运行证据冲突时同时列出。静态配置不修改 canonical Step、角色或层归属，也不充当实测工作量或硬件识别结果。

Host / NPU 各保留五类阶段。缺少独立边界或未采集的阶段使用虚线色块，耗时与占比留空；等宽色块仅为阶段目录，不表示顺序或持续时间。平均执行跨度单独显示，真实设备流使用选中 Step / 层调用的时间位置。未核验 Input Prepare / Sampling 边界时，既有 forward 范围不冒充阶段独占耗时；Free 缺少完整设备任务覆盖证据时保持未测量。

Host 算子下发仅统计已有唯一 runtime connection 链中的提交 API：同一 API 不因对应多个 kernel 重复累计，线程内取区间并集、跨线程求和；多 Step 共享归属的调用不计入。`execute_model` 整体耗时不替代下发开销。独立 Tokenizer / Detokenizer、阶段用途、同步/异步阻塞语义、访存独占时间、通信字节和 MFU 缺少证据时保留名称与缺口。

DP 元数据同步作为 Host 侧的角色定位锚点：Target 调用归属 `execute_model`，Draft 调用沿 `sample_tokens → propose_draft_token_ids → proposer` 识别，并核对源码中的 Draft 标记。报告逐 Step 列出同步函数、内部 CPU `all_reduce` 和等待耗时；三者存在包含关系。两类同步在 Host 时间线上标出起止位置，后续模型执行通过 canonical Step 和角色关联。NPU 边界继续取关联设备事件，模型内 MoE 通信使用设备侧统计。

角色定位要求源码匹配、Python 父链唯一、同步对完整且顺序有效；重复调用、缺失配对或 Draft 参数冲突时保留诊断。单 Rank 定位不要求跨 Rank 时钟校准；跨 Rank 对齐仍需已核验的 DP 组、Host 时钟和两次同步区间匹配。同步次数取实际记录，不能把某次观测到的 35 对作为固定轮数。新报告在 `drilldown.dp_sync` 保存锚点，离线 timeline 的 Host 事件标为 Target / Draft DP 元数据同步。

层分析沿用已核验的运行结构与层标记；只展示完整匹配的层调用。算子按名称与输入输出签名聚合，三类图共享所选 Rank / Step / 模型 / 层。新生成报告保存 `drilldown` 数据；旧报告可继续渲染已有边界与指标，但缺失的活动流与层调用需要重跑生成器，不能从静态层数补造。

## 热点、盘点、摘要与磁盘索引

### 自动补充数据与入口输入

逐 Step 阶段与设备覆盖：`report` / `multi-rank` 现在自动读取 `task_time.csv` 和设备采集元数据。经核验的 Python 父链、Host→Device flow 用于输入准备、采样/校验及输出返回；输出等待与处理分列，NPU 阶段取活动并集，旧 forward 跨度保持原定义。全部任务逐条核验后，才提供全导出 stream 口径的逐 Step Free；未知类型、缺行或多时钟时仅保留候选间隙。驱动/频率原始值不推断编码或规格。

多 rank 资源汇总逐份加载并仅保留指标视图、硬件和身份字段，释放无需汇总的层/算子明细。若所有 Rank 已写完而汇总/导出中断，可在原命令后加 `--resume`：只恢复汇总和导出，要求相同 manifest/选项，重新核对原始 trace、kernel、Rank 快照、运行源码、补充来源及配置。缺少完整 Rank 快照或哈希变化则拒绝恢复；修改分析规则或输入后应在新目录完整重跑。恢复不是重新解析原始 trace。

`configs/kv-input-reviewed.json` 约束 Attention KV 消费张量的参数身份、源码哈希和输入顺序。已识别的 `ori_kv` / `cmp_kv` 存储精度与全局配置分开，不代表全部缓存组件。新增 `phase_samples.csv`、`device_gaps.csv`、`kv_tensors.csv`、`missing_data.csv` 可追溯到 Step、Forward、事件和 CSV 行；同时进入补充 JSON、摘要和 HTML。缺项清单区分关联、覆盖、范围、运行值与计数器缺口，详见 Skill 的数据来源参考。

`report` 和 `multi-rank` 自动读取各 rank 同目录的 `operator_details.csv`、`api_statistic.csv`、`step_trace_time.csv`，无需新参数。缺文件不影响已有分析；表头不支持、无效值、设备冲突和缺测值在 `supplementary_data.json` 中单列。CSV 原范围汇总不参与 canonical step 的均摊或跨卡有效范围换算。

- Host 算子 Self/Total、分层 API 汇总及导出器 Free 在总览的独立 Rank 选择面板展示，不受 Step 筛选影响。`step_trace_time.csv` 的导出 Step 暂不自动映射 canonical step；逐 step NPU Free 仍需窗口与覆盖证据。
- 已关联的 `aclmdlRIExecuteAsync` 图下发纳入 Host 下发阶段；同一 API 关联多个设备事件时去重，并与同名、同层级 API 汇总对照。只覆盖已关联下发子集，不包括所有 Host 工作。
- 模型入口识别复用唯一 kernel 匹配及 canonical forward。首个适配器由 `configs/network-input-reviewed.json` 和运行源码哈希约束，支持已核验 DeepSeek V4、显式 TP=1 的 Cast→Embedding 前缀。记录转换前 `input_ids` Shape/Dtype/Format、转换后 dtype 和执行 token 位置数；有效 token、padding 和未识别参数保持未知。其他模型、变更源码、共享归属或不完整前缀列为缺口。
- 输出 `supplementary_data.json`、`entry_inputs.csv`、`host_operator_summary.csv`、`host_api_summary.csv`、`exporter_free.csv`。多 rank 的 CSV 位于 `ranks/<rank>/`，主目录 JSON 汇总各 rank；完整输入、解析状态、来源哈希与入口证据可追溯。`inventory` 增加后三类 CSV 的轻量表头检查，`summary` 提供有界补充数据摘要。

模型入口明细随 Rank / Step / 模型选择变化；测试条件中保留用户配置声明，并在没有声明入口输入时显示已识别的执行输入。详细统计边界见[数据来源与入口输入](.github/skills/profiling-analyze/references/data-sources.md)。

热点按算子名及输入/输出 Shape、Dtype、Format 区分。单 rank 报告增加 `views[].hotspots` 与 `report_hotspots.csv`；原 `operators` 名称汇总和带 stream 的 `signatures` 保留为明细。跨 Rank、层内、平均每层、Pareto 图和 CSV 都保留同一 `variant_id`，不把本地 stream/task ID 当成跨 Rank 变体身份。缺失签名单列，不与已知签名合并；同一变体跨流累计仍按唯一匹配事件统计。新的 `operator_data.json` / `rank_operators.json` 使用 schema 2；旧 schema 1 名称汇总可读，但不能恢复已经丢失的签名，需从原始数据重跑才能获得变体统计。

```powershell
python -m profiling_analyze inventory --profile D:\data\profiles --output D:\analysis-output\inventory-new
python -m profiling_analyze index --profile D:\data\ASCEND_PROFILER_OUTPUT --output D:\analysis-output\index-new
python -m profiling_analyze steps --profile D:\data\ASCEND_PROFILER_OUTPUT --trace-index D:\analysis-output\index-new\trace.sqlite3 --output D:\analysis-output\steps-new
python -m profiling_analyze summary --input D:\analysis-output\workload\report_data.json --top 10
python -m profiling_analyze diagnose --input D:\analysis-output\workload --output D:\analysis-output\candidates-new
```

- `inventory`（`--root` 是 `--profile` 别名）递归发现导出目录，默认最多 4,096 个目录，只检查文件大小、最多 4 KiB Trace 前缀、64 KiB CSV 表头前缀和不超过 1 MiB 的采集元数据。输出命令输入缺口，不声称事件数、Step 或采集完整性已经核验。
- `summary` 投影已有报告的概览指标、原公式/单位/分母、覆盖状态和变体热点；默认 Top 10，可用 `--top 1..100` 调整。证据 ID 和 Step ID 有界采样并明确总数及截断状态。完整事件和审计仍在原报告。读取已有报告时流式跳过原始 audit/kernels，并复用已保存的跨 Rank 概览统计。`report` 和 `multi-rank` 自动生成同样的 `summary.json`。
- Trace 分析 CLI 默认使用 SQLite 磁盘索引，位于输出父目录的 `.profiling-cache/`；`--cache-dir` 可指定缓存目录，单 rank 可用 `--trace-index` 指定预建索引。索引位于原始输入与本次分析输出之外，完整扫描两种 JSON 根形式，保留原数组序号、Decimal 时间及未参与分析的事件，不按查询窗口裁剪归属输入。
- 索引复用检查源文件完整字节 SHA256、索引文件 SHA256 和 schema；源内容改变即重建，大小/mtime 不是可信替代。构建先写临时库，再原子发布；源变化、损坏或截断不会作为成功索引发布。`.sqlite3.json` 是索引校验元数据，应与 SQLite 一起保留。未知已有文件不会被当作索引覆盖。
- `TraceIndex.query(name=..., phase=..., start_ns=..., end_ns=..., max_rows=10000, timeout_s=10)` 返回原始序号和原始事件，查询上限溢出报错，不静默截断。查询窗口表示覆盖筛选，不是 Step 因果归属。随机读取缓存最多 512 条，并按原始 JSON 字符串估算限制为 8 MiB；单条 JSON 值上限为 32 Mi 个字符。关联模型、被保留的有效事件和报告对象仍可能随数据量增长，不能宣称整个分析过程为常量内存。兼容 API `load_trace()` 返回列表，新增 `iter_trace()` 提供流式遍历。
- `diagnose` 是独立入口，输出 `candidates.json`：已归属成员间隙、跨 Rank 变体调用量差异、同变体同调用次数的平均单次耗时差异。每条候选含观测值、证据位置、替代解释、缺少的证据和下一步验证。默认触发值为间隙比例 0.25、Rank 比值 1.5、至少 3 次调用，可用 `--gap-ratio`、`--rank-ratio`、`--min-calls` 调整。它们是调查条件，不是已确认瓶颈或通用硬件阈值。当前不实现跨运行 A/B 比较。

`inventory`、`summary`、`diagnose` 的 `--output` 可省略以打印 JSON；指定时仍要求新建或空的独立输出目录。原有分析的归属证据、输入只读和统计分母规则保持不变。

## 环境与运行

Python 3.10+，仅标准库，无需安装依赖。已在 Python 3.11.9 验证。父目录 requirements-dev.txt 中的 Jupyter 包不是 CLI 依赖。在本仓库根目录运行：

```powershell
$python = '..\.venv\Scripts\python.exe' # 或已有 Python 3.10+ 解释器
$profile = 'D:\your-data\ASCEND_PROFILER_OUTPUT'
$config = 'D:\your-model\config.json'
& $python -m profiling_analyze --help
& $python -m profiling_analyze steps --profile $profile --rank-id rank0 --output D:\analysis-output\steps
& $python -m profiling_analyze timeline --profile $profile --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\timeline
& $python -m profiling_analyze stages --profile $profile --config $config --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\stages
& $python -m profiling_analyze copies --profile $profile --output D:\analysis-output\copies
& $python -m profiling_analyze communication --profile $profile --output D:\analysis-output\communication
& $python -m profiling_analyze top --input D:\analysis-output\stages --output D:\analysis-output\top
& $python -m unittest discover -s tests -v
```

输出必须为新目录或空目录，且不与输入相同或互相嵌套；重复运行使用新的输出路径。错误以 `error:` 提示并退出 2；失败可能留下部分产物，不应据此宣称分析成功。

## Decode 工作负载总报告

算子资源热力图使用 `kernel_details.csv` 的 ratio：Cube 为 `aic_mac_ratio`，Vector 为 `aiv_vec_ratio`，HBM 为每次调用的四个 MTE ratio 有效值最大值。同名算子按有效记录的 kernel 耗时加权，显示百分比，色阶固定为 0～100%。无效值、缺失值和零耗时记录不参与 ratio 加权。通信列使用该通信算子累计 kernel 耗时除以当前轮次及模型范围内全部已匹配算子累计 kernel 耗时；沿用通信分类规则，融合通信计入整个 kernel 耗时，不表示通信链路利用率。非通信算子的通信列及其他无法计算的单元格显示“-”。悬停可查看字段、公式及覆盖率。

已有报告可从保存的 CSV 原始记录刷新热力图及算子/签名导出，无需重新读取 trace：

“算子资源”的表格和条形图共用 Cube、Vector、HBM 和通信耗时占比；累计 kernel 耗时在相邻的“算子耗时”中展示。前三项 ratio 使用固定 0～100% 条形尺度，不跨算子求和或再次归一化；缺省值显示“—”。图表随第四章的 Rank、Step、模型和层范围切换。

```powershell
python -c "from profiling_analyze.workload_report import refresh_ratios; print(refresh_ratios(r'outputs\reports\rank0-workload'))"
```

“分析方法与采集上下文”的 `batch_size` 可通过 `report --batch-size 4` 记录用户确认的每 rank 分析假设；该参数必须为正整数，不从 `--max-num-seqs` 自动推断，也不改写 trace 实测耗时或现有资源估算。只有启动配置时简写为 `4（--max-num-seqs）`，不标为实际测量值。`draft 投机步数（含 bonus token）` 按 `num_speculative_tokens + 1` 计算，单元格只展示结果，例如 `8`。完整来源、配置方法及测量状态保留在参数明细和 JSON 中。

`report` 将同一 canonical step、完整 kernel CSV 与运行源码证据整合为单个离线中文 HTML，不重切 host/device 轮次，不依赖历史手工拼页脚本或仅有阶段子集的排名。页面按上述四章组织，使用一份 `report_data.json`；该命令处理单 Rank Decode 总报告，多 Rank 对齐与汇总使用 `multi-rank` 入口。

```powershell
& $python -m profiling_analyze report --profile $profile --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\workload
# 指定按型号查询并匹配的官方规格；默认假设须有明确适用确认
& $python -m profiling_analyze report --profile $profile --associations D:\analysis-output\steps\step_attribution.json --hardware-config .\configs\hardware-dv200-1.8g.json --output D:\analysis-output\workload-custom-hardware
```

- 生成 `workload_report.html`，单文件内嵌汇总与图表；配套 `report_data.json`、`report_views.csv`、`report_operators.csv`、`report_signatures.csv`、`report_kernels.csv`、`report_validation.json`、`run_parameters.md` 和 timeline/associations 目录。完整 trace 不塞入主 HTML，无 CDN/网络依赖。大数据 HTML 内置 gzip 压缩，需要支持 `DecompressionStream('gzip')` 和 `Blob.stream()` 的现代 Edge/Chrome；不支持会显示明确提示，最低浏览器版本未认证。允许与 steps 相同的三个 runtime 参数从原始输入构建。
- 默认概览统一排除按 host execute 时间排序的第一轮，首轮单独完整保留。其余轮次全纳入，不加异常阈值或慢轮榜。MODEL 设备侧执行耗时为主，主机整轮为辅助；多轮比例先累计分子分母，不直接平均百分比、不将分母总和冒称采集墙钟。
- 原始 kernel 全量匹配 canonical 成员，不受 attention/MoE 层内映射缺口限制。主排名按原始算子名，点击下钻完整签名；计算/通信/融合kernel为主，拷贝/等待/管理另表。份额分母是去重算子累计执行时间，辅助的模型设备侧执行耗时比例允许超过100%。
- 通信默认模型成员范围，整轮设备范围补充，host单列；通算融合含计算，不能等同网络时间。零通信观测不同于缺失关联。
- 型号已知时由 Agent 主动查询官方公开规格，并匹配采集核数/SKU；不要求用户抄写性能表，详见[硬件规格主动查询](.github/skills/profiling-analyze/references/hardware-specifications.md)。展示信息使用 `hardware.performance`，估算配置使用独立 schema。CLI 未显式传入规格时仍有 DV200 默认文件，但 Agent 仅在已有明确适用确认时才能采用。估算 schema 的必需字段、TFLOPS/bytes/s/bytes 单位和校验保持不变，不以猜测填补未知容量、带宽或精度映射，无默认效率倍率、3μs/14μs开销。
- 矩阵估算由 `resource_estimates.py` 和 `configs/resource-source-contract.json` 审查指纹约束：FMA=2，dense/batch有效维度确认才计算；MoE实际分组值、packing或混合峰值不足单列缺口。只估算矩阵主体与逻辑外部张量IO，未覆盖项不填0，不外推全模型。默认峰值归一化值不是MFU；B/T不是实测HBM带宽。
- Cube/Vector/MTE原始字段保留有效样本和记录值，核间聚合语义未验证时不提升整卡利用率。可选 `counter_time_semantics=per_kernel_time` 必须附 `counter_time_semantics_evidence`；否则默认unverified。所有指标区分实测/估算/配置/缺失，不能再次乘已逐调用记录的次数。
- MFU、实测HBM/网络利用率、TPOT、输出吞吐和接受率缺输入时标未测量。已有压测工具源码不证明本次实际参数，用户确认丢失的文件不反复索要。重要结论仅来自可核验的观测，不自动写优化收益。

详细范围、公式和验收见 Skill 的 [工作负载报告契约](.github/skills/profiling-analyze/references/workload-report.md)。

### 概览间隙指标与已有报告刷新

MODEL 概览同时显示三个独立的逐 step 算术均值（默认排除 FIRST，单轮仍保留）：

- `main_to_draft_gap_ns`：`max(0, draft.start − main.end)`，仅两角色均有设备成员且同设备时钟时有效。重叠或逆序表示零正向分离，不表示零重叠；不是 MODEL 活动空洞。
- `main_internal_gap_ns`、`draft_internal_gap_ns`：各角色设备侧执行耗时减该角色设备活动时间（成员事件区间并集）；并发事件只算一次。不是已证明的设备空闲或可优化收益。
- 多 forward 时，同一 step 的同角色全部成员合成一个阶段包络（最早开始至最晚结束）。阶段间指标只算 main 包络结束到 draft 包络开始的正向分离，不累计各 forward 转换间隙；交错阶段包络重叠时为0，各角色内部间隙仍独立计算。
- 每项分别报告合格/所选 step 数及排除原因。缺角色、缺时钟或角色内多个时钟为 null，不补零；不同角色时钟不影响各自内部间隙，但不能计算跨角色分离。main/draft 视图保留相同的三个具名指标，其他指标仍按所选范围统计。原 `gap_ns` 仍为当前范围设备侧执行耗时减设备活动时间，不被替换。

已有完整报告可从保存的 `audit.device_events` 重新计算这些间隙，不读取大型原始 trace，也不复用旧 gap 数值：

```powershell
python -c "from profiling_analyze.workload_report import refresh_gaps; print(refresh_gaps(r'outputs\reports\rank0-workload'))"
```

刷新先验证报告集合和唯一事件身份、角色成员一致性，再暂存并替换 `report_data.json`、`report_views.csv`、`report_validation.json`、`workload_report.html`。原始 profiling、关联 artifact、算子与资源估计不修改；这是对保存证据的派生指标刷新，不声称重新核验原始输入或重新估算资源。保存证据缺失或不一致时失败，需用正式 `report` 命令在新目录重新生成。

## 已实现的场景与输出

| 命令 | 输入与分析 | 主要输出 |
| --- | --- | --- |
| `report` | trace + 完整 kernel CSV + canonical artifact/运行源码证据；首轮单列、模型通信、名称→签名、资源实测与估算 | workload_report.html、report_data.json、report_* CSV/验证、参数表、配套 timeline 与关联产物 |
| `steps` | trace；rank-local CPU candidates、唯一 flow 与 graph replay 候选；不需要模型 config | step_attribution.json、step_summary.csv、event_associations.csv、device_forwards.csv、association_issues.csv、flow_links.csv |
| `timeline` | trace + 同一 step artifact；host 线程、NPU 流、forward 执行区间及关联；可重复 `--step` 筛选 | timeline.html、timeline_trace.json、timeline_stages.csv、timeline_summary.csv、timeline_gaps.csv、timeline_relations.csv、timeline_diagnostics.csv、timeline_metadata.json；保留完整关联 artifact |
| `stages` | kernel_details.csv + trace_view.json + 模型 config；主模型 graph replay、draft CPU/NPU flow；HcPre/HcPost 分段；配置映射 HCA/CSA/SWA；attention/MoE/input/output/between_stages；可选 `--main-stream` | forwards.csv、stages.csv、layer_type_mapping.csv、stage_operators.csv、stage_operator_summary.csv、unassigned_operators.csv、analysis_metadata.json；同时产生 copies 报告 |
| `top` | 上述阶段 CSV + 可验证的关联 artifact；按 canonical step/模型范围及既有层类型、阶段、forward 汇总；流/输入输出 shape/dtype/format 分开 | step_operator_* CSV/JSON/HTML；原 attention_top20.csv、layer_top20.csv（有主 attention 时）、forward_top20.csv、stage_top20.csv、operator_signature_summary.csv 保留 |
| `copies` | trace + kernel CSV 时间原点；execute_model 中输入与 attention metadata 准备；H2D/inplace D2D；enqueue/dequeue/API/flow 链及异常时钟 | preparation_copy_details.csv、preparation_copy_phases.csv、preparation_copy_summary.csv、preparation_copy_items.csv、preparation_copy_metadata.json |
| `communication` | trace + 统一 step 归属；逐设备域通信/计算重叠与单列 host 统计；保留 runner execute → sample → FIFO get_output 的历史覆盖视角 | step_communication_summary.csv、step_communication_details.csv/json、step_communication_metadata.json、step_communication_report.html；原 communication_* CSV/JSON/HTML 保留 |

`profiling_analyze/stages.py`、`communication.py` 提供可复用函数；`io.py` 校验 trace；`__main__.py` 提供 CLI。Notebook 可直接导入模块，例如 `from profiling_analyze.stages import export_top20`；先确保 notebook 的工作目录为仓库根目录。API 调用方负责指定安全输出目录；CLI 额外执行输出保护。

## 运行源码确认与阶段证据

用户确认本次运行源码及配置后，用 `steps --runtime-root <目录> --runtime-script <脚本> --runtime-config <模型config>` 只读加载。三项须一起提供，输出不能覆盖输入。`configs/runtime-dspark-reviewed.json` 保存已逐条审查的源码内容哈希和符号，不是运行源码副本；哈希不匹配时保留待审查，不猜测新版本语义。

新增 `runtime_evidence.json`（亦包含于 canonical JSON），分别列出源码契约、配置条件、trace 匹配和动态缺口。后续通过 `--associations` 加载时重建并验证源码/配置和完整 trace，不依赖历史证明脚本。

- 源码确认 worker 串行调用及 execute 临时状态由 sample 消费；配合 trace 父调用/线程/顺序可以确认状态契约，仍不虚构 request/state generation。
- 对当前支持配置 FULL_DECODE_ONLY 与已观测 execute→_model_forward→replay，`phase=decode_path`。这是 uniform decode 执行路径，源码允许已有状态的 P/D 交接，不等于每个请求均为纯 decode 或 warmup 已排除。
- DSpark 源码与实际 forward 父链匹配后确认角色、并行候选生成；7 个候选不等于 7 次 forward；DSpark 层数按其源码配置路径解释，不能套用 `num_nextn_predict_layers`。
- `role_verified` 仅表示已确认模型角色，`role_verification_scope` 明示不保证成员完整性。原 graph 序列/activation、runtime 线程桥接、Event 地址代次匹配的置信度保持独立，不因源码提供而全部升级。
- 层内 attention/MoE 顺序由模型源码和标记对共同验证；时间交集、shape/config 算子命名仍按其证据解释。clock/capture 缺口不被源码补全。

默认无 runtime 输入时保留原有保守行为。所有源码与 trace 均留本地，脚本从不执行；用户已确认源码时，不再用“部署版本未知”笼统否定已核验的静态语义。

## 统一 step 泳道与统计

同一份 `step_attribution.json` 是可视化、逐 step 通信和算子占比的关联依据，而不是用 host 时间窗重切设备任务。先运行 `steps`，其他 trace 命令传 `--associations`；`top` 从 stages 目录读取对应 artifact。保留已有导出名与 FIFO/forward 汇总，新逐 step 产物与历史口径明确分开。

```powershell
& $python -m profiling_analyze timeline --profile $profile --associations D:\analysis-output\steps\step_attribution.json --step rank0:execute:000 --step rank0:execute:001 --output D:\analysis-output\timeline-two-steps
& $python -m profiling_analyze communication --profile $profile --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\communication-linked
& $python -m profiling_analyze top --input D:\analysis-output\stages --output D:\analysis-output\top-linked
```

- `timeline.html` 是可本地打开的中文离线泳道图，含阶段 duration、step 选择和原始事件定位信息；不依赖外部资源。host 事件与 device 事件保留各自线程/流和起止，合成 forward 执行区间与实际活动分层，未知/冲突保留可见诊断。缺失的 Tokenizer、Scheduler、DeTokenizer 不补造，main/draft 之外的未知图组不自动升级为模型计算。
- `timeline_trace.json` 为 Trace Event JSON：`ts/dur` 使用微秒，先将整数 ns 减去明确原点再转换；原始绝对 ns 与 source event ID 保留在 args。导入文件不仅使用无 BOM 的 ASCII 字节，JSON 解析后的字符串也保持 ASCII：新增显示标签与提示用英文，其他非 ASCII 文本用可逆的字面反斜杠转义显示（例如实际字符串 `\u8bbe`，文件中写作 `\\u8bbe`），HTML/CSV 原文不变。本机 MindStudio Insight 8.3.0 实测会在内部破坏解码后的中文及详情响应，所以单独 `ensure_ascii=True` 不足以解决。完整导出已通过独立 8.3.0 解析服务导入、全量 slice 落库及详情接口验证；GUI 显示仍需具体版本实测，也不声称其是完整 Ascend profiler 工程。泳道横向对齐与关联连线不证明跨时钟校准，不能把横向距离当作已验证的 CPU→NPU 延迟。
- 逐 step 通信统计基于唯一归属设备事件，不再用 FIFO round_N 代替 canonical ID。通信累计时长、区间并集、与独立计算重叠分别给出；占比分母明确到设备范围，不混入 host Gloo。缺少 output/FIFO 仍可统计已归属设备活动。原有 FIFO CSV/HTML 保留为历史时间覆盖视角。
- 逐 step 高耗时算子沿用阶段 CSV 的完整签名，按事件/算子身份去重，以该范围已纳入 kernel 的累计时长为分母。仅有阶段数据的子集覆盖不是全 trace 工作量，也不是整轮墙钟占比；未知或歧义归属不能强行均摊。各类别/模型范围不能直接相加为延迟。
- 逐 step 通信产物：`step_communication_summary.csv`、`step_communication_details.csv` / `.json`、`step_communication_metadata.json`、`step_communication_report.html`。按 canonical step 与设备时钟域统计，`ALL_UNIQUE_STEPS` 使用各 step 设备执行区间的并集而不是相加；审计保留未知/共享/冲突，host 统计单列。默认先查看这份 HTML，旧 `communication_report.html` 仍用于 FIFO 覆盖对照。
- 逐 step 算子产物：`step_operator_summary.csv`、`step_operator_top20.csv`、`step_operator_signature_summary.csv`、`step_operator_details.csv`、`step_operator_metadata.json`、`step_operator_report.html`。按 `cpu_step_id × model_scope`（all/main/draft/other）展示；重复阶段成员只计一次，输入缺少或无法验证 canonical artifact 时通过 metadata 明确 unavailable，不伪造 step 分配。
- 关联中的 phase/role/质量分别按证据保留，图和报告不自行按序号把 unknown 改名 Decode。通过上述 runtime 源码契约校验后的 `decode_path`、角色确认由 canonical artifact 传递，各消费者不能再硬编码 unknown/unverified 覆盖它。用户运行脚本作为配置依据，分析报告另存中文关键参数表；不相关运行日志不得用于本次统计。

## 统一步骤关联（v1 基础层；当前默认另叠加下文 v2）

```powershell
& $python -m profiling_analyze steps --profile $profile --rank-id rank0 --output D:\analysis-output\steps
& $python -m profiling_analyze stages --profile $profile --config $config --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\stages-linked
& $python -m profiling_analyze communication --profile $profile --associations D:\analysis-output\steps\step_attribution.json --output D:\analysis-output\communication-linked
```

所有 trace CLI 均使用 `attribution.py`，省略 `--associations` 时自动构建相同模型；指定时按完整 trace 内容摘要及当前规则重新验证，拒绝错 trace、修改过的关联和旧规则结果。`--rank-id` 仅设置本地命名空间，不证明跨 rank 对齐；载入 artifact 时以 artifact 命名空间为准。

共享产物：`step_attribution.json`（完整模型及计数）、`step_summary.csv`（CPU candidate）、`event_associations.csv`（全部设备事件）、`device_forwards.csv`（设备 forward candidate）、`association_issues.csv`（unknown/conflict/shared/cross-boundary）、`flow_links.csv`（原始 source/target/device ID 与证据）。事件 ID 使用 rank + 原数组下标，同一 trace 各模块一致。时间字段为绝对 ns；CPU execute 耗时、设备 span/设备活动时间/累计算子时间分开，禁止互相相加为延迟。没有 capture 完整性与 output 对象关联证据时，全部 step 为 partial，排除完整轮次延迟，报告排除数量；output 事件及其结束保留在 issues，step 的 output_end 留空。phase 默认 unknown，不以目录名推断 Decode。

- CPU 候选由已支持 runner 的 execute_model X 事件识别；flow source 必须唯一、端点须唯一匹配设备 pid/tid/开始时间（允许导出 1ns 舍入差）。flow 的类别、名称、scope、id 类型共同限定作用域；id2.local 限同 pid，id2.global 与 Ascend trace id 可跨 host/device pid。复用 ID 的多个 source、缺失端点、未支持的中间 t 链均拒绝推测配对。合法唯一 source 的 fan-out 保留全部 endpoint；不同 flow 冲突不做 last-write-wins。
- Graph 以 device pid/Model Id/connection_id 保留成员，过滤动态 sentinel Model Id。连接 ID 可跨 replay 复用：仅在各设备 stream 重复 task/name 序列一致、重复次数相同时产生 `graph_sequence_inferred` 候选；这不是显式 replay ID 或 CPU 因果映射，辅助 stream 按其自己的重复序列保留完整成员，不用 CPU 窗口裁剪。截断或不一致归为 conflict，不静默补齐。未关联成员不会因为同 graph 就继承 CPU step。
- main、graph_unknown、draft_mtp_candidate 分开。dspark forward 内唯一 flow 可定位 draft 候选成员，但 `role_verified=false`：名称与本地源码不足以证实部署的 MTP/接受 token/Decode 语义。没有按交替顺序配对 main 与 draft。
- stages 保留兼容 `main_N/draft_N` 别名，并增加 canonical `device_forward_id`、事件 source ID 和 CPU ID；top 复用/复制同一 artifact，并在签名汇总保留 canonical IDs。模型专属层验证仍然严格；steps 不需要模型 config，可在阶段不支持或 trace 不完整时先输出保守证据。
- communication 新增 `communication_attribution.csv`：完整设备事件及独立 causal 字段，未唯一归属不得按 step 累加。原 CSV/HTML 与 round_N 仍是 **legacy FIFO 窗口覆盖**，不是 CPU/device step ID；分区数值保持兼容。CLI 遇到缺失 FIFO 时保留关联产物与 unavailable 原因，不伪造窗口/HTML。原直接 `analyze(profile, output)` 调用仍保留 FIFO 校验失败行为。
- copies CLI 使用共享 flow/step 并留空未经验证的跨时钟差值（含 raw 字段）；原直接三参 `export_data_copies` 保留历史差值，明确标为 legacy、不代表可信延迟。新增调用可传 `associations=build_associations(events)` 使用安全模式。任何 raw timestamp 跨 CPU 边界记录只是纠偏线索，时钟未验证时不证明物理相交。

本地验证：Python 3.11.9，完整单 rank 1,271,149 trace events，35 CPU candidates，50,429 device events；6,300 唯一 flow 关联 CPU，44,129 unknown；35 main + 35 graph_unknown 序列推定候选、35 draft 候选。全部 35 CPU step 因完整性/output 关联未证实排除完整延迟。stages 保留 21,210/33,845 kernel，12,635 显式未分配；2,905 copy 明细跨时钟字段留空。以上为本次数据观测，不是其他模型验收阈值或完整 Decode 支持。

## 扩展关联链（规则 v2）

`chains.py` 在直接证据模型之上增加可审计的 inferred 链，新增 `association_chains.csv` 和 `missing_evidence.csv`；完整链也写入共享 JSON。旧 artifact 会因规则结果不一致被拒绝，需重新运行 steps。

- Python id/parent id 按 pid/tid 作用域验证唯一性及父子包含，追踪 replay→execute、dspark forward→sample、Event record→异步 output 构造及 synchronize→get_output。
- execute→sample 不是盲 FIFO：必须在同一已记录 worker_busy_loop 父调用、同一 runner 线程形成一次 execute / 一次 sample 的非重叠状态转换。依据本地 `execute_model_state` 写入、消费并清空代码；重复 execute、缺失父链拒绝映射。由于没有 runner 对象/部署 revision 标记，该关系仍是 source-derived inferred。
- runtime 的 connection_id 唯一匹配设备任务；实际线程通过唯一 host tid 桥接，或经 pid-scoped enqueue_to_dequeue flow 精确匹配 Dequeue 开始。pseudo pid 与 host pid 桥接保留 inferred，多个来源不按时间强行消歧。
- main graph 只有在唯一 MODEL_EXECUTE 设备标记覆盖 main replay 开始、相同 Model Id 的重复序列每 activation 唯一且设备成员不越过下一 activation 时才扩大关联。不是 CPU 窗口裁剪；因 export 没有显式 replay generation/model-handle 边，映射仍 inferred。
- output 不用 FIFO：pid + Python Event 对象地址的 record epoch 匹配 get_output 内 synchronize，并要求 record 的父链经过 sample 的 async-output 构造。考虑地址后续复用，期间重录、构造父链缺失、多个 output 均拒绝。未有 generation/request ID，整体仍 inferred。
- 唯一 source 的显式 s/t/f flow 保留中间事件 ID，不跨时钟排序。多 source ID 复用仍拒绝：需要 flow generation 或显式作用域，不能用顺序猜配。

以下为无 runtime 契约输入的 v2 历史验证：完整选定 rank 验证：原 44,129 unknown 降至 35；6,300 evidence_linked 保持、44,094 inferred；105/105 device forwards、35/35 output 均有可审计映射。残余 35 个均为 DAVID_EVENT_RECORD，经 API/queue 回溯到 async_output_busy_loop 线程，却缺少具体 Python record/request 上下文，不能硬挂相邻 step。它们不是“设备事件丢失”，而是关联身份缺口。未记录的内容包括部署 revision、request/state ID、graph replay generation、Event generation、capture 完整性及跨时钟校准。因此全部 step 仍不参与“完整且已验证延迟”统计，但已分别报告观察到的 forward/output 链及具体 blocker，而非笼统缺链。phase、MTP 算法语义仍未证实。

## 可配置通信规则（v1）

这是**通信判定规则通用化，不是通用 profiler**；trace schema、FIFO 轮次推断与时钟假设不变。省略参数保持原默认分类与统计数值：

```powershell
& $python -m profiling_analyze communication --profile $profile --communication-config .\configs\communication-exclude-gloo.json --output .\reports\communication-no-gloo
```

JSON 根字段仅允许 `schema_version`（必填、整数 1）、`base_profile`（必填、`ascend_default`）、`include_categories`、`disable_rules`、`rules`。后三项省略分别采用默认前三类、空数组、空数组；显式空 include 表示不纳入任何通信类别。未知字段/类别/操作/domain、重复 JSON 字段或 id、非法正则、未知禁用 id 均报错，不静默回退。

固定类别：`device_collective`、`fused_communication`、`host_gloo`（默认纳入），`device_copy_unknown`、`host_collective_candidate`（默认不纳入）。`compute` 是独立设备计算 fallback，不能在用户规则或 include 中指定。用户规则结构：

```json
{"id":"verified.custom","category":"device_collective","domain":"device","match":{"op":"exact","value":"VerifiedCollectiveName"}}
```

- `domain` 仅为 `device`（args 含 `Physic Stream Id`）或 `host`（不含该字段）。`exact` 为全名相等，`prefix` 为前缀，二者区分大小写；`regex` 使用 Python `re.search`，可显式写 `(?i)`，需要全名时自行加锚点。仅使用可信配置，复杂正则可能耗时，当前无正则超时机制。
- 用户规则按数组顺序优先、首个命中获胜；其后按既有顺序执行未禁用内置规则，最后检查设备 Task Type 的计算 fallback。重叠规则不报错，由顺序确定，命中计数只记获胜者。
- 可禁用 id：`builtin.moe`、`builtin.collective`、`builtin.point_to_point`、`builtin.memcpy`、`builtin.gloo`、`builtin.host_candidate`。`builtin.compute` 为保留 id，不可禁用。禁用规则可能使原事件走后续规则或 compute；**排除类别不同于禁用规则**，排除后保留分类，不会转为 compute。
- 为兼容历史数据，内置 Gloo/host candidate 保留原先对非 core 设备标记事件的匹配；core 设备任务不被这两条内置规则抢占。用户 `host` 规则始终严格按 domain 匹配。
- `configs\communication-custom-example.json` 仅演示 exact/prefix/regex，名称为虚构占位符，不能未经证据直接套用。先选择默认或已确认配置，以实际事件调用 `load_config(path).match(event)` 预览 category/matched_rule_id/rule_source/exclusion_reason（不需要运行轮次推断）；核对 domain、名称和实现语义后才使用。不得为了提升覆盖率擅加未知规则。不存在单独 preview CLI；可在小型合成事件或已有本地样例上用 API 预览，不能截断真实 trace 冒充完整分析。
- 原 `classify(event)`、`partition(records, windows)`、`analyze(profile, directory)` 调用兼容，均支持追加 `config`（路径、dict 或 `load_config` 返回对象）；批量事件优先复用解析对象，避免逐事件重复编译规则。

CSV details 新增 `matched_rule_id`、`rule_source`（user/builtin）、`exclusion_reason`（纳入时为空，否则 `category_not_included`）；保持原明细范围：轮次内已识别非 compute 事件。`included_in_related`、四分区、HTML 与 metadata 使用同一配置。各类别 `_union_us` 仍显示观测覆盖，不受 include 影响；`nonfused_observed_union_us` 为纳入类别去掉融合类别后的并集，并非纯网络时间。

metadata 新增 `effective_config`（归一化配置及有效内置规则、fallback、语义版本快照）、`config_hash`（规范 JSON SHA-256）、`rule_hit_counts`（包含零命中有效规则与 fallback）、`unclassified_event_count` 和 `unclassified_name_summary`。计数范围为全 trace 正时长 X 事件、去重和窗口裁剪之前；不是 CSV 行数或去重 event_counts。未知名称摘要只保存前 100 个不同的 256 字符前缀与次数，另记溢出事件数，前缀可能合并，不是精确 Top-N；不新增逐事件未知列表。有效快照含审计字段，不是直接重载的输入配置。相同有效配置 hash 稳定，用户规则顺序会影响 hash。

多卡聚合使用正式 `multi-rank` 入口；汇总核对各 rank 的 `config_hash` 一致，并另外验证采集窗口、schema 和时钟，hash 相等并不证明这些条件成立。

## 输入、单位与限制

- 仅支持现有 Ascend 导出 schema，不宣称通用 Chrome/PyTorch/MindSpore/Nsight 格式兼容。trace 可以是事件数组或含 `traceEvents` 的对象，分析依赖特定事件名、args、flow 与 graph 字段。
- kernel CSV 必须包含 Name、Stream ID、Task ID、Start Time(us)、Duration(us)，UTF-8/BOM 均支持。缺少 shape/性能计数器仍可统计时间，但相应推断保留 unknown。
- 配置要求正整数 num_hidden_layers，以及覆盖主模型每层的 compress_ratios：128=HCA、4=CSA、0=SWA；draft 类型不套用主模型配置。标记/图成员/flow 校验失败时拒绝猜测。
- 输入时间为微秒，Decimal 转整数纳秒进行区间运算；小于 1ns 的部分截断。CSV `_us` 是微秒，HTML 使用 ms/%。`start_us/end_us` 相对 metadata 记录的原点。
- full kernel duration 是累计算子时间；`in_stage_us` 是与阶段交集。跨阶段算子可能出现多次，Top 在每个 scope 内按 kernel_id 去重，不能跨 scope 直接相加。kernel-time share 不是墙钟占比。
- 性能字段报告有效样本算术均值、最大值和 valid_count，不把缺失计数器当 0；ratio 限 [0,1]，cube utilization 限 [0,100]。bound 是资源 ratio 最大值提示，不等于已证实瓶颈；shape/config 步骤映射是启发式。
- 通信默认包括设备 collective、MoeDistribute 融合算子、host Gloo；默认未知 memcpy、host candidate 不计入通信总量，可通过通信配置显式改变纳入类别。四分区互斥，ALL_UNIQUE_WINDOWS 使用轮次窗口并集。融合包含计算、Gloo 可能包含等待，不能称为纯网络时间或每 token 成本。
- 拷贝方向源于 host 算子语义，不是逐地址验证；不完整链、精确 buffer 身份、跨时钟异常保留显式状态，不填补缺失值。
- 不自动去 warmup、不估算关键路径加速。跨 rank 对齐使用独立的 `multi-rank` 入口和经核验的同步区间、共同标识或显式映射；不按时间接近硬配。Trace CLI 完整流式建索引，按 rank 顺序分析；关联和报告仍保留有效事件，需评估工作集。CLI 不支持截断 trace 做完整轮次分析。

## 多 rank 负载分析

```powershell
python -m profiling_analyze multi-rank --manifest inputs.json --output D:/analysis-output/multi-rank-new
```

从各 rank 完整原始 trace 独立识别 step，再建立映射、筛选共同有效 step 并统计。默认通过主模型/draft 两次 DP AllReduce 的执行区间自动对齐：验证源码及 sync→all_reduce→wait 父子链、同一 DP 组、可比较主机时钟、两个阶段共同正重叠、相互唯一及执行顺序。自动分组不使用相同局部编号、固定时间差窗口或人工映射，也不改变 NPU 成员。源码/时钟/同步依据不足、缺卡或歧义均保留原因。共同标识和用户确认的 `alignment_mapping` 继续兼容。旧的 `timestamp_candidates: true` 和非空 `sync_tolerance_ns` 已移除，会提示迁移。主机时钟依据保存在 `synchronization_contexts.json`；同主机集群导出可用 wall/monotonic 锚点换算，跨主机需显式已核验的 `clock_mapping`，不据此声称校准了 NPU 时钟。首轮和采集收尾单独筛选；尚未对齐时显示“待对齐”，已对齐但被筛除时显示“未纳入”。详细审计保留重建质量，页面的对齐数量只显示数字。

总览表先按 rank 累计相同有效 step，再计算各卡合计、每卡平均、单卡最大、单卡最小；趋势图逐 step 计算跨 rank 平均、最大、最小。HTML 另提供所有 rank 的原始曲线和完整映射/筛选表。四类资源按相同有效 step 汇总各 rank 的原生计数器与逻辑工作量估算，实测/估算分表，提供合计、平均、最大、最小及逐 step 趋势；百分比和速率按每卡累计分子分母重算，合计不适用。算子变体 Pareto 支持跨 rank 累计/平均切换；输入/输出签名参与跨 Rank 身份，主报告保留参考 rank 的资源贡献和流水明细。即使跨 rank 统计暂不可用，也保留可独立查看的明细。清单格式、时钟规则和产物见 [多 rank 流程](.github/skills/profiling-analyze/references/multi-rank.md)。

## 验证与数据管理

### 设备报告的已确认模板

“Rank 与 Step 分析”提供多 Rank 计算/通信总览，使用逐周期资源摘要，无需预载全部 Rank 的任务明细。支持堆叠/簇状柱形、计算/通信占比折线、平均/累计、排序及 Top N，与本章 Step 范围联动。堆叠分量为未重叠计算、未重叠通信、重叠、Free 与其他设备活动；占比按每 Rank 的累计分子/分母计算。各 Rank 只按本地周期范围统计，不按同序号建立跨 Rank 同轮映射。

设备报告默认 `--analysis-scope npu`：生成时不包含 Host 处理阶段及 Host 下发开销卡片，总览使用“NPU 阶段耗时”标题。需要同时展示已有 Host 证据时，可在 `device-report` 或 `device-template` 中显式使用 `--analysis-scope host_npu`；没有已测量业务阶段时仍隐藏对应的处理阶段卡片。已有 API 与来源证据保留在数据附件中，不因页面隐藏而删除。

`device-report` 默认使用四章布局：部署与测试配置、推理耗时总览、Rank 与 Step 分析、模型层与算子分析。Rank 单选，Step 使用两端滑动条且各章独立筛选，默认 All 包含首周期；Target/Draft 子阶段表直接显示。模型层、真实任务时间线、完整算子签名、资源热力图和组件时间贡献共用本章筛选。MFU、纯访存耗时、通信字节与同步/异步语义缺少依据时保留缺项；通信相关任务与计算的区间重叠不证明通信完全掩盖。

`device-report` 和 `device-template` 优先沿用声明的源压缩包主体生成 HTML 文件名；缺少源名时按模型、阶段、BS、S、硬件和采集时间命名，并提供同名 `zip_filename`，保留 `workload_report.html` 作为兼容入口。模型优先取 `case.model_name`，阶段取有本次依据的 `case.phase` 或 `workload.phase`，Batch 标注作用范围，硬件取 `hardware.name`。采集开始时间来自每 Rank 的 `PROF*/host/start_info.collectionDateBegin`，结束时间来自同一目录的 `end_info.collectionDateEnd`；不同输入组分别展示，不合并成跨节点同步窗口。`report_presentation.json` 保存名称及时间来源，新建报告也写入 `report_data.json.presentation`。缺失字段明确标注，不用分析运行时间代替采集时间，也不从目录名或仅凭 graph 模式推断阶段。

设备报告另行接入 `kernel_details.csv` 的访存流水线 PMU 时间：`aic_mte2_time(us)`、`aiv_mte2_time(us)`、`aic_mte3_time(us)`、`aiv_mte3_time(us)` 的有效值合计作为“访存流水线累计时间”；MTE1、Fixpipe 单列。Step、模型、层与算子明细显示来源字段和有效 Kernel 数。模型与层按含有效数据的执行样本取均值，逐字段注明样本数；缺失值不补零。访存占比的分母是含有效访存指标的 Kernel 累计执行时间，流水线并行时可超过 100%。这些 PMU 数值不进入墙钟时间分区，不伪造流水线起止位置，不计算计算与访存重叠；跨 Step 窗口边界的 Kernel 计数器不按比例截断，单独列出未计入数量。

已有完整设备报告可使用 `python -m profiling_analyze device-template --input <原设备报告目录> --output <新目录>` 换用模板，无需重读原始 trace。该入口读取原报告的 `report_data.json`、各 Rank 的 `device_events.csv`、`kernels.csv` 与 `supplementary_data.json`，核验原归属及 Free，输出离线 HTML、分 Rank 延迟加载数据和 `template_validation.json`。新页面通过相对路径链接原审计报告，原报告需与新报告一同保留。原输入只读，不沿用 Mock 的示例数据。

合成 unittest 覆盖四命令端到端、SWA-only 排名、输入/输出保护、区间重叠去重、FIFO 歧义、shape 签名、缺失/无效计数器、拷贝链与跨时钟异常。测试文件位于 tests；测试产物仅在仓库根目录唯一命名的 `.test-artifacts-*` 下生成并清理，不写 outputs 或真实数据。真实数据 smoke 可以只对已有阶段 CSV 执行 `top`，无需加载巨大 trace。

相对父脚本修复：无效 ratio 污染均值；Top 假定 HCA/CSA 必定存在且漏 SWA；FIFO 未拒绝异线程 sample。原有断言回归已迁入 unittest。

通信配置 v1 使用小型合成 unittest 验证默认旧分类交叉回归、默认统计数值、exclude Gloo、exact/prefix/regex、自定义优先与冲突、全部 32 个类别子集分区守恒、错误配置无回退、hash 稳定性、有界未分类摘要及 CLI/HTML 一致性。历史真实 kernel/Top smoke 不代表本次重跑；本次不加载真实大 trace，不修改真实数据或 outputs。专用 Pylance MCP 不可用，引用查询与编辑器诊断可用；执行事实由已配置 Python 3.11.9 的 unittest 提供。

`data/`、`outputs/`、`reports/` 被 Git 忽略。原始输入只读，报告可能含绝对路径、调用栈等敏感信息，应本地保留。仓库不配置 remote、不提交数据；提交前仍需人工检查。Skill 见 [.github/skills/profiling-analyze/SKILL.md](.github/skills/profiling-analyze/SKILL.md)。

已有多 rank 报告补算资源：`python -m profiling_analyze.rank_resources --report <报告目录>`。从清单中的原始 trace 和 kernel CSV 重新计算，沿用经确认的映射、有效 step 和硬件规格，生成 `rank_resources.json`、`rank_resource_statistics.csv`、`rank_resource_trends.csv` 并刷新报告。

已有多 rank 报告补算算子：`python -m profiling_analyze.rank_operators --report <报告目录>`，完整读取原始 trace/CSV，沿用已确认的共同有效 step，生成 `rank_operators.json` 和 `rank_operator_statistics.csv`，刷新 Pareto 累计/平均切换与各 rank 明细。

Pareto 同时支持“总体 / 具体层 / 平均每层 / 层外或未归属”，并保留跨 rank 累计/平均切换。层数与顺序来自经核验的运行配置、源码和 forward 内层标记；不均摊跨层算子。平均每层仅统计层内算子，按当前 MODEL/main/draft 范围的层数求平均，再跨 rank 汇总。`ranks/<rank>/operator_data.json.layers` 保存层边界及校验结果，`rank_operator_layer_statistics.csv` 导出具体层和平均每层统计；总体与各层加层外分区按变体核对次数和耗时，旧报告沿用名称口径且不能与新变体结果混合。
