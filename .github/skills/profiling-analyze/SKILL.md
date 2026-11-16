---
name: profiling-analyze
description: '分析 Ascend profiling 导出与 NPU tracing，生成本地性能报告，并基于减层实测进行 TopK、EP、层数外推及跨 profiling 对照。'
metadata:
  version: '1.5.10'
  argument-hint: '提供 profiling 数据路径、采集工具和分析目标'
---

# 模型 Profiling 分析

使用本地分析器读取 PyTorch Ascend Profiler（`torch_npu.profiler`）导出的 trace 与 kernel 明细，并检查同次导出的 `operator_details.csv`、`api_statistic.csv`、`step_trace_time.csv`，补充 Host、API 和导出器 Free 证据。文件可用性、统计范围与 CLI 实际接入状态分别核验。

分析采用“调用者确认的模型与部署配置 → 运行源码 → 算子结构/签名 → tracing 事件”关联链。Host 调用链完整时与设备证据交叉核验；调用链缺失或仅采集 NPU 时，主动检查模型结构驱动的设备边界重建，不将 Python 调用栈作为所有设备分析的前提。具体方法和当前 CLI 边界见[模型、算子与 Tracing 重建](references/model-trace-reconstruction.md)。

## 减层外推与跨 Profiling 专题

需要将减层采样外推到全层、调整 TopK / EP / 节点数，或对照多个 BS / 投机参数时，读取[减层外推工作流](references/ep-extrapolation.md)。`ep-extrapolate` 调用已核验的归档解析器，从原始 kernel CSV 生成原生 JSON 和交互报告；`ep-report` 直接重绘该 JSON。报告支持独立选择 GroupMatMul 方法，以及“方法一 · 跨节点份额外推”“方法二 · 历史通信比值外推”“沿用实测耗时”三个 D/C 场景。

专题报告按实测、层与算子、周期与阶段、外推、通信参考、条件及来源组织完整明细，使用固定目录和 KaTeX。该专题采用独立布局；下文四章结构适用于设备结构 / 工作负载报告。已有测试条件沿用当前会话与 manifest，仅补齐当前计算必需且尚无依据的字段。维护 skill 或仅重绘已有结果时，直接执行对应维护任务。

## 正式报告流程

MFU 优先使用可核验的公式估算：结合算子 Shape/Dtype、语义、耗时和对应硬件峰值计算可覆盖部分，不因没有 FLOPs 计数器一律标“未测量”。区分执行 Shape、有效工作量和模型配置场景，展示公式、分母、覆盖率与假设；步骤及当前 CLI 见[MFU 公式估算](references/mfu-estimation.md)。

硬件公开规格由 Agent 主动查询：用户提供型号后，先从本次采集提取核数、设备身份等，再查询厂家官网/白皮书并匹配档位，补齐可查的算力、内存、缓存与互联指标。不要要求用户逐项提供 TFLOPS 或带宽；只询问现有证据无法确定的型号/SKU、实机选项或配置冲突。公开理论规格与本次实测分列，具体步骤见[硬件规格主动查询](references/hardware-specifications.md)。

生成单 rank 或多 rank 正式报告，以及更换测试 case 或输入后重跑报告时，按 **读取文件 → 列出已知配置 → 集中询问缺项 → 生成并核验报告 → 导出分享包** 执行。详细清单、输入格式与示例见[测试条件收集](references/test-conditions.md#报告前的配置收集)。

1. **读取文件**：先读用户提供的测试条件、模型配置、实际启动脚本和采集元数据，沿用本次 case 已有的用户说明。同时按[数据来源与入口输入](references/data-sources.md)检查同次导出的相关 CSV；网络输入先尝试从源码、入口调用链和算子签名提取，Host 耗时与 Free 先核对已有数据，再判定缺项。只读检查，不执行启动脚本；不从目录名猜配置。
2. **列出已知配置**：在聊天中展示“配置项 / 当前值 / 来源 / 状态”表，区分已知、待确认、冲突、用户确认无法提供和不适用。至少覆盖模型结构及减层/裁剪、加载方式、节点与卡数、Rank 映射、DP/TP/EP/PP、Batch 及作用范围、网络输入与输入输出长度、投机解码是否启用及具体方法、通信模式与实际通信算子、执行模式和采集范围。
3. **集中询问缺项**：按[调用者确认清单](references/test-conditions.md#模型与部署的调用者确认清单)向调用者集中确认尚无本次运行依据的模型、投机方法、并行与通信配置。源码默认值、附近配置文件和 trace 中的算子名称只能作为待确认线索；不能默认启用 MTP 或使用 DSpark。EP、PP、通信模式等字段即使不阻塞 CLI，也要在这里询问，不能首次遇到缺失就直接写“未提供”交付。允许用户补充数值/路径、确认提取结果、说明未知/无法提供/不适用，或明确要求按已列缺项继续。沿用已有明确答复及调用者指定的本次实际配置；不重复询问已处理项。
4. **生成报告**：收到答复并核验后，使用本次配置生成报告；用户已明确允许保留的缺项按缺失展示，受影响指标不补造。等待期间可继续不依赖缺项的检查和统计，但不能将正式报告作为已完成产物交付。输入齐备时无需再问一次“是否开始”。设备结构报告默认使用已确认的四章模板：部署与测试配置、推理耗时总览、Rank 与 Step 分析、模型层与算子分析；保留单选 Rank、独立的双端 Step 滑动条、直接显示的 Target/Draft 子阶段表。已有设备报告换用该模板时使用 `device-template --input <原报告目录> --output <新目录>`，复用已核验配置和归属，不重新收集同一 case 的条件。

5. **导出分享包**：报告完成核验后，逐份调用 `export --input <报告目录> --output <与命名HTML同名的ZIP路径>`，每份报告一个 ZIP，解压后直接打开该报告的命名 HTML，不生成统一入口。默认使用分享版，用户要完整归档时才用 `--mode full`；用户明确不要压缩包时遵从其要求。完整打包 Web 界面、各 Rank 数据和页面依赖，核验链接、ZIP CRC 与文件哈希；新建或更新交付包后在独立目录解压，检查页面和交互能否脱离原目录工作。逐份交付 ZIP 链接、大小和打开说明。详细范围及失败处理见[分享包交付规则](references/delivery.md#正式报告的分享包导出)。Skill 依次调用报告命令与 `export`；直接调用报告 CLI 时，打包需另行调用 `export`。

这是测试信息收集，不是操作授权。**Approve for me / 自动审批不替代配置答复**；审批通过、提问工具返回、超时和预选项均不表示用户确认。缺少计算必需输入时，明确受限指标或改用已获授权的可执行范围，不能用默认值掩盖缺失。

仅查询 trace、阅读或导出已有报告、修改报告文案/布局或维护本 Skill 时，不启动整套配置收集。沿用同一 case 已核实的配置；用户更改条件或要求重新分析时，检查受影响字段。

网页标题保留完整模型、阶段、Batch 范围、硬件及采集时间。单组 HTML / ZIP 优先沿用源 profiling 压缩包主体，例如 `10t_e224_dp16_ep16_bs4_s7_api1_decode_1101.html/.zip`。来源使用 `case.profiling_archive` 或 `case.source_archive`，已按压缩包命名的 `case.name` 可直接复用。保留 `s7`，对应 `num_speculative_tokens`；文件名仅用于检索，分析参数继续取已核验配置。超长主体压缩前缀并保留参数标签和短哈希，使文件名含扩展名不超过64字符。缺少源包名时沿用配置命名并纳入 S。单组外推在源主体后加 `_ext`；跨采样总览包含 Batch 范围、全部 S 和源/目标 EP，并在索引中保存各源包名称。ZIP 顶层直接放命名 HTML、`assets/` 和 `data/`，每包单独解压。命名与附件交付见[交付规则](references/delivery.md)，页面结构见[报告模板](assets/report-template.md)。

仅分析 NPU 时，设备报告使用默认 `--analysis-scope npu`，模板生成时移除所有 Host 展示卡片，总览标题为“NPU 阶段耗时”。调用者要求联合分析 Host/NPU 时使用 `--analysis-scope host_npu`；只展示有依据的 Host 数值，没有已测量业务阶段时不生成可见的占位处理卡片。原始 Host/API 证据继续保留在附件中。

## 使用依赖

- **Python 执行环境**：确认已配置的 Python 3.10+ 可运行；分析器仅使用标准库，无需安装第三方 Python 包。解释器或虚拟环境不必与 Skill 同目录。
- **分析器仓库完整性**：确认本地 `profiling-analyze` 仓库包含 `profiling_analyze` 包、`configs/` 和 `README.md`。
- **外推归档引擎**：仅 `ep-extrapolate` 需要本地 `ascend-ep-extrapolator` checkout，通过 `--engine-root` 指定。`ep-report` 与其他既有入口使用自身所需的输入。

## 输入

根据用户的**分析目标**和**本地输入路径**选择入口。让分析器检查文件和事件；用户只需提供所选任务缺少的输入。

### 同次导出的补充证据

| 数据来源 | 优先用途 | 范围要求 |
| --- | --- | --- |
| `trace_view.json` + 运行源码 | 模型入口、逐 step/forward 归属、Host 调用和设备区间 | 保留原始事件 ID；入口算子需确认参数用途 |
| `kernel_details.csv` | 算子输入/输出 Shape、Dtype、Format；入口执行张量与 token 位置数 | 与 trace 唯一匹配；权重、常量、转换后张量不冒充模型入口 |
| `operator_details.csv` | Host 算子 Self / Total 耗时及热点 | 无时间戳或 step 标识时只做原导出范围统计；阶段拆分需关联 trace |
| `api_statistic.csv` | 算子/图下发、拷贝、同步等 API 的次数与累计耗时 | API 类别分列；汇总不能均摊成逐 step 下发时间 |
| `step_trace_time.csv` | 已导出的 Computing、Communication、Free 等指标 | 核对 Step 标识与窗口；无 step 标识的汇总不得替代共同有效 step 统计 |
| `task_time.csv` | 全 stream 设备任务覆盖核验与逐 Step Free | 同次 trace 逐条匹配；控制等待、事件管理和图包络不作计算活动 |
| `PROF*/device_*/info.json.*` | 驱动、核数、频率等采集元数据 | 保留原始值与来源；未核验的版本编码、频率单位不推断 |
| 同目录 `*.async_llm.*.pt.trace.json[.gz]` | 前端引擎命名调用次数、含子调用耗时、同线程区间并集 | 独立进程/文件窗口；未关联请求和 Step，不按 Rank 重复累加 |
| `ascend_pytorch_profiler_*.db`、`analysis.db`、`cluster_analysis_output/cluster_analysis.db` | 表/字段覆盖、PMU 原值、任务 waitNs、Rank 身份及专家表 | 原导出范围，CSV 与数据库不重复累计；空表不是零工作量 |
| `PROF*/host/data/*mc2_comm_info.slice_*`、解析日志 | 原始记录可用性与导出失败原因 | 当前只记录 MC2 文件证据，不猜二进制格式或通信字节 |

详细字段、关联方法和验收见[数据来源与入口输入](references/data-sources.md)。后三类 CSV 是按任务检查的补充来源，不自动成为所有 CLI 的必需输入；是否由当前命令消费，须检查实际实现和产物。先记录“已采集但未接入”“范围不匹配”或“关联未确认”，不要一律写“未采集”，也不要在现有证据可用时先要求重新打点。

| 输入入口 | 路径及目录内容 | 适用任务 |
| --- | --- | --- |
| 原始减层采样：`ep-extrapolate --cases --engine-root --output` | 归档 schema 2 cases JSON、原始 kernel CSV / Rank 目录、显式源/目标模型和本地脚本根 | 源8主＋3草稿契约下的三种 D/C 场景、独立 GMM 选择、全层及跨 case 报告 |
| 外推结果重绘：`ep-report --input --output` | 已有原生 `model_architecture_report.json` | 基于原结果生成专题 HTML，保留状态、全量明细及配置 |
| 轻量盘点：`inventory --profile` | 单个导出目录或包含多个导出目录的父目录 | 只检查文件元信息、Trace 前缀、CSV 表头及小型采集元数据；不证明完整采集，不需要模型/硬件配置 |
| 补充来源：`sources --profile --output` | 单个导出目录或本次采集父目录 | 完整扫描前端 trace、只读数据库和同目录原始记录，输出独立 HTML/JSON/CSV；不重算 canonical Step |
| 紧凑摘要与候选诊断：`summary/diagnose --input` | 已有报告目录或 `report_data.json` | 摘要投影现有指标；诊断输出附证据和验证方法的候选，不自动修改原报告 |
| 预建索引：`index --profile --output` | 完整单 rank `trace_view.json` | 流式构建 `trace.sqlite3`，其他 trace 命令可用 `--trace-index` 复用 |
| 原始 profiling 目录：`--profile` | 单个 rank 的 Ascend 导出目录，目录内直接包含 `trace_view.json`；执行 `stages`、`copies`、`report` 时还须有同次采集的 `kernel_details.csv` | 轮次、泳道、阶段、拷贝、通信、总报告；不传单个文件或混合多 rank 的父目录 |
| 多 rank 原始 profiling：`multi-rank --manifest` | JSON 清单逐项列出物理 rank ID 和导出目录；每个目录包含完整 `trace_view.json`，关联字段和时钟校准按已核验信息配置 | 各 rank 独立识别 step → 跨 rank 对齐 → 筛选有效 step → 负载时延、资源与算子统计；保留原始事件 |
| 已有阶段结果：`top --input` | 本工具生成的阶段目录，至少包含 `stages.csv`、`stage_operators.csv`；逐 step 排名还需保留可验证的 `step_attribution.json` | 不重新读取 trace 的 Top20 |
| 已有报告：`refresh_gaps(directory)` | 本工具生成的报告目录，包含 `report_data.json` 及其中完整的 `audit.device_events` 等审计证据；仅有 HTML 不足以刷新 | 从保存证据重算间隙，原地更新派生产物 |

仅为所选任务补充以下输入：

| 输入 | 何时需要、格式与缺失处理 |
| --- | --- |
| 测试条件 `--test-conditions` | `report` 可读 schema 1 JSON，记录 case、models、deployment、hardware、software、workload、speculation、execution、capture。可用[配置模板](../../../configs/test-conditions.example.json)，也可由 Agent 将用户答复整理成文件；缺项先走正式报告流程，不把模板中的 null 当作用户已确认未知 |
| 静态模型 `--model-config` | `report` 可独立读取本次 Target 模型 JSON，适用于 dummy load；不要求权重文件或位于运行源码目录。Draft 配置放在测试条件的 `models.draft`；静态配置不代替运行角色/层归属证据。多 rank 在 manifest 中使用 `test_conditions`、`model_config` 路径字段 |
| 模型配置 `--config` | `stages` 必需：模型 JSON，含正整数 `num_hidden_layers` 和覆盖主模型每层的 `compress_ratios`；当前支持值为 128/4/0，见[字段校验](references/analysis-workflow.md#输入目录与字段校验)。其他基础 trace 命令不要求它 |
| 运行源码证据 | 确认运行路径/角色时，为 `steps` 或 `report` 同时提供 `--runtime-root` 源码根目录、`--runtime-script` 实际启动脚本、`--runtime-config` 模型 JSON；后两者必须在源码根目录内。未提供时仅做保守归属，不执行启动脚本 |
| 已有归属 `--associations` | 复用同一次完整 trace 的 `step_attribution.json`；没有时先生成 `steps`。不能直接拼接另一 rank、改动过的 trace 或旧规则 artifact |
| 硬件规格 `--hardware-config` | Agent 依据型号主动查官方规格，并与本次核数/SKU匹配；展示规格写入 `hardware.performance`，资源估算所需字段齐备时才接入 `--hardware-config`。不让用户抄写公开性能参数；只询问无法确定的实机档位/选项。官方匹配值可直接用，未匹配的默认假设仍需明确依据，缺字段不补造 |
| 通信规则 `--communication-config` | 仅自定义 `communication`/`report` 分类时提供 JSON v1；未提供使用 `ascend_default`，字段契约见仓库 README |
| 分析范围 | 新建归属可指定 `--rank-id`（默认 `local`，只作命名空间，不选择数据文件）；`timeline --step` 可重复指定已有 canonical step ID，默认展示全部。其他范围按对应命令能力处理 |
| 产物路径 `--output` | 分析和 index CLI 必需，用户可省略：使用用户指定路径，否则在调用 Skill 前的用户工作目录下的 `outputs/reports/` 中选新建独立目录。切换执行目录前解析成绝对路径并传给 CLI；不能与输入相同或互相嵌套。inventory/summary/diagnose 不传时打印 JSON。报告刷新使用既有报告目录 |

从采集文件或用户说明中确认工具版本、实际 batch 和请求阶段；目录名与启动上限不足以确定这些值。缺少必需输入时，列出文件或字段及受影响的命令。继续完成不依赖这些输入的 trace 统计。

## 缺失信息的询问与继续条件

先检查文件和会话记录，沿用用户已有的确认。正式报告收集本次报告相关的测试配置；单项分析只询问当前任务所需、且仍缺少的信息。

1. 使用宿主的 `question` 工具，说明受影响的步骤、发现的缺口、需要的路径或字段，以及补齐后要执行的分析。具体场景见[缺失信息收集](references/missing-information.md)。
2. 宿主没有 `question` 时，使用当前模式允许的等价工具，如 `request_user_input_async`。没有提问工具时用文字提问，并说明工具不可用。
3. 等待有效答复后，再执行依赖该信息的命令、计算和结论。异步工具返回、超时、无回复或预选项均不算答复。等待期间可检查其他输入。
4. 收到回复后核验输入，再继续受阻步骤；只追问本次集中清单中尚未回答或仍有冲突的项目，避免重复整张清单。用户无法补齐输入时，列出未测量项，按其确认的假设或可执行范围继续。已说明丢失或排除的资料不再索取。

## 定位与执行

1. 先按原工作目录将用户相对路径解析为绝对路径。Skill 可能通过目录链接发现；在分析器仓库根运行命令，工作区若有 `profiling-analyze/` 子仓库则进入它。
   执行目录与产物目录分开：先记录调用 Skill 前的用户工作目录，以它解析输入、输出、中间产物和缓存路径，再切换到分析器目录。默认输出为 `<用户工作目录>/outputs/reports/<本次新目录>`；缓存放在用户工作目录的 `outputs/.profiling-cache/`，通过 `--cache-dir` 显式传入支持该选项的命令。不要因切换目录而把相对 `outputs/` 写进 Skill 安装目录或分析器源码目录。用户明确指定的路径优先；若原工作目录本身就在 Skill 安装目录或分析器源码目录内且没有指定外部输出位置，先询问本次结果保存位置。生成的配置、manifest、日志和临时分析脚本也保存在用户工作目录的本次任务目录；已有结果不自动搬移或删除。
2. 读取[分析工作流](references/analysis-workflow.md)确认证据和统计边界；执行前读取[CLI 入口](scripts/README.md)及[仓库 README](../../../README.md)中对应命令、schema 与限制。只检查目录、文件大小、表头和小范围样例，不把大 trace 全文送入对话。trace 命令完整解析选定 rank，不截断后冒充完整分析。
3. 按任务表选择命令。生成多份逐 step 产物时，先执行 `steps`，再用 `--associations` 共用本次 `step_attribution.json`；`top` 沿用 stages 的 artifact。使用现有 CLI，历史 outputs 拼页脚本不作为分析入口。
4. CLI 输出到新建独立目录或空目录，输入与输出不能相同或互相嵌套。例外：同一 case 的全部 Rank 快照已完成、仅汇总/导出中断时，可按 [CLI 入口](scripts/README.md) 使用 `multi-rank --resume` 恢复原输出；它先核验快照与来源，不算新一次原始解析。遵守用户落盘范围；未要求保存报告时在回复解释结果，必要的 CLI 中间产物与原始输入分离。默认本地分析、不上传原始数据、不执行用户启动脚本。
5. 核对退出码、metadata、验证结果和生成文件。退出 2 时记录错误，停止依赖该结果的步骤；部分产物按失败记录保留。需要补充输入时，按上节提问并等待答复。保持原始输入名称和参数证据，按错误原因处理。

| 用户任务 | 最小输入与 CLI | 可核验输出 |
| --- | --- | --- |
| 补充 MFU / FLOPs 估算 | 已有设备报告 → `estimate-mfu --input`；可选本次 `--runtime-root` 与 `--runtime-script` 启用已审查模型场景 | 算子/层/模型/周期的公式估算、精度峰值、覆盖率、场景假设、`mfu_estimates.json` 与数值/成员不变核验；再导出分享包 |
| 导出或分享已有报告 | 每份报告目录/HTML 分别执行 `export --input ... --output <同名ZIP>`；完整报告归档加 `--mode full` | 每份报告独立 ZIP，直接打开命名 HTML；页面依赖、全部 Rank 页面数据、打开说明、SHA256 清单、CRC/内容校验及 `.validation.json`；不重算 trace |
| Host Python 调用缺失时的设备报告 | 原始 rank 清单＋已确认模型/投机/执行配置＋本地源码 → `device-report --manifest --output`；当前显式适配 DeepSeek V4 / DSpark / TP1 / Target graph / Draft eager | 设备周期独立身份、模型/层/阶段成员、全窗口与逐周期统计、未归属任务、四章 HTML/JSON/CSV；不伪造 CPU Step 或跨卡同轮映射 |
| 判断数据与命令入口 | 目录 → `inventory` | 候选目录、文件、表头、缺失输入；完整性标为 not_checked |
| 接入现有补充证据 | 原始目录 → `sources`；正式 `report` / `multi-rank` 自动接入 | 前端调用、数据库 PMU/waitNs、空表/缺表、原始 MC2 清单；范围与缺项分列 |
| 阅读已有报告概要 | report_data.json → `summary` | 指标原值、公式、分母、覆盖率、变体热点及有界证据样例 |
| 组织待验证的性能解释 | report_data.json → `diagnose` | 成员间隙 / 变体调用量 / 同变体平均单次耗时差异候选；替代解释、缺失证据、下一步实验 |
| 建立轮次/核验归属 | trace → `steps`；不需要 kernel CSV、模型 config | canonical artifact、step/event/forward 表、issues/chains/missing_evidence |
| 泳道/Trace JSON | trace + 同一 artifact → `timeline`；`--step` 可重复 | 离线 HTML、Trace JSON、阶段/边界 CSV、metadata |
| 模型层内阶段 | trace + kernel CSV + 受支持模型 config → `stages` | 阶段、完整签名、未归属表、metadata；附 copies |
| 已有阶段 Top20 | `stages.csv` + `stage_operators.csv` → `top`；逐 step 还需可核验 artifact | 排名/签名 CSV；逐 step HTML/metadata；子集范围说明 |
| 输入准备拷贝链 | trace + kernel CSV → `copies` | copy details/summary、链与时钟质量 |
| 通信及计算重叠 | trace + 同一 artifact → `communication` | canonical step 统计、host 单列；legacy FIFO 覆盖另列 |
| 多 rank 负载分析 | 原始 trace 清单 → `multi-rank`；可选运行源码、关联字段契约 | 各 rank 归属、映射和筛选 JSON/CSV、统计表、趋势、HTML、输入哈希校验 |
| 单 rank Decode 总报告 | trace + 完整 kernel CSV + 同一 artifact → `report` | `workload_report.html`、JSON/CSV、验证、参数表、timeline/associations |

## 按任务读取

Trace CLI 默认完整流式扫描并建立磁盘索引，缓存放在输出父目录的 `.profiling-cache/`；可用 `--cache-dir` 或单 rank 的 `--trace-index` 指定独立位置。缓存位于原始输入与分析输出之外，复用时核验原始字节 SHA256 和索引校验和。原始数组序号保持不变；范围查询不是事件归属，不能先截断窗口再建立因果链。索引限制读取缓存，但后续关联模型和报告仍会随有效事件数增长。

| 条件 | 必须读取的规则 |
| --- | --- |
| 从模型结构识别 NPU 阶段/Decode，Host 调用链不全，或解释并行与通信模式 | [模型、算子与 Tracing 重建](references/model-trace-reconstruction.md)；先确认本次模型与部署，再建立结构、事件、通信组的证据链；工作流支持与 CLI 自动化支持分开 |
| 生成报告、补齐缺失指标，或核查模型入口、Host、API、Free | [数据来源与入口输入](references/data-sources.md)；先查已有导出，区分执行 token、有效 token、导出汇总与逐 step 指标 |
| 生成单 rank 或多 rank 报告、整理测试配置 | [测试条件与配置说明表](references/test-conditions.md)；正文先交代测试 case 与条件，关键配置前置、完整明细展开，再展示性能结果 |
| 生成总览小结或 Host/NPU 推理阶段时间线 | [推理流程时间线模型](references/inference-timeline.md)；两侧各五类独立统计，Free 为 NPU 空闲，保留真实并发与阶段覆盖状态 |
| 解释运行源码/阶段/角色，或用户提供启动脚本、要求报告参数表 | [运行证据与参数](references/runtime-evidence.md)，含源码核验与扩展链 |
| 导出泳道/Trace、逐 step 通信或 Top20，解释跨时钟位置与占比 | [可视化与负载统计](references/timeline-statistics.md)；含 MindStudio ASCII 与服务/GUI 验证边界 |
| 硬件性能表为空、生成报告或资源估算 | [硬件规格主动查询](references/hardware-specifications.md)及[工作负载报告契约](references/workload-report.md)；按型号主动查询与匹配，只有未解决的实机歧义才询问用户 |
| 多 rank 分析或跨 rank step 对齐 | [多 rank 分析流程](references/multi-rank.md)；使用 `multi-rank` 入口；默认验证主模型/draft 的 DP AllReduce 同步区间，兼容共同标识和显式映射；条件不满足时保留未对齐 |
| 自定义通信分类 | 分析工作流的通信验收、仓库 README 的“可配置通信规则”；使用 `load_config(path).match(event)` 预览，没有 preview CLI |
| 用户要求正式报告、交付或清理 | [交付与清理](references/delivery.md)、[报告模板](assets/report-template.md)；仅报告任务需要完整交付清单 |
| 仅刷新既有报告间隙 | 仓库 README 的“概览间隙指标与已有报告刷新”，使用 `refresh_gaps`；不声称重验原始输入 |
| 维护此 Skill 或执行评测 | [行为评测](references/behavior-evaluation.md)；普通分析无需加载评测用例 |

## 证据与统计口径

- 设备结构与工作负载报告固定四章：“部署与测试条件”“整体耗时总览”“Rank / Step 分析”“模型层与算子分析”，顺序及内容归属遵循[报告模板](assets/report-template.md)。观测、瓶颈候选与验证建议归入总览；统计口径、数据质量、复现与验收信息作为总览展开明细，不另编主章节。第一章按[测试配置说明表](references/test-conditions.md)覆盖场景、模型、精度、硬件、软件、并行、Batch、请求负载、缓存、投机解码、执行配置与采集范围。配置、分析假设和实测分开；沿用用户已确认的 batch 测算口径。报告配置缺失先集中询问，已确认保留的缺项不阻塞其余可测分析。

- 报告上下文参数行使用简洁数值：Batch 必须标明作用范围，vLLM 可显示“每 DP Batch size：4（--max-num-seqs）”，同时列出全局 DP、本节点 DP 与全局 Batch size 的换算；不能将每 DP、单卡和整个集群混用。设备报告用“每个DP投机推理出的Token数”替代本节点 Batch 展示项，按每 DP Batch ×（候选数 + 1）重算并注明每轮配置上限；不当作实测接受数。`每请求每轮投机 token 数（含 bonus）` 只显示计算结果，如 `8`。详细公式、缺项处理与来源见[工作负荷报告契约](references/workload-report.md#指标与公式)。

- 文档、生成脚本及产物遵循[统一时间术语](references/analysis-workflow.md#统一时间术语)：起止范围称“设备执行区间”，区间长度称“设备侧执行耗时”，事件区间并集的总时长称“设备活动时间”，去重算子时长之和称“算子累计执行时间”。数据字段名保持兼容；部分观测不得表述为完整一轮耗时。

- CPU 调度与设备执行分别识别，通过经核验的 ID/flow/graph 证据关联。设备边界来自关联成员，不能用 CPU 时间窗裁剪、按序号配对或用 FIFO 覆盖代替因果归属。unknown/conflict/shared/partial 单列，不均摊。
- 缺少 Host 父链时，以调用者确认的模型结构、实际投机方法及运行分支约束设备序列匹配；匹配通过可形成模型角色和设备边界的重建证据，不因缺少 Python 调用栈一律标不可分析。记录直接观测与结构重建的区别、逐周期验证和未归属成员；不把已识别模型主体升级为完整请求延迟。DSpark 只是可选适配实例，新方法按其源码建立规则。
- NPU 模型阶段包含主体 forward 之外的模型计算，例如特征投影与 context KV 预计算；输入和 Attention 元数据归入 Input Prepare，采样、投机校验及结果复制归入 Sampling / Verify。通过完整程序、张量签名和事件依赖补齐阶段归属，并核验事件保留、活动/Free 守恒及 forward 边界不变。阶段定义、相邻周期重叠片段与逐周期验收见[模型、算子与 Tracing 重建](references/model-trace-reconstruction.md#模型主体之外的-npu-阶段)。
- 并行策略、通信语义、通信实现与物理传输分开：先确认 DP/TP/EP/PP 的组和设备范围，再解释具体通信算子。相同 AllReduce 名称不唯一确定并行维度；融合通信不拆造纯网络时长，导出器通信列为零不证明无通信。
- 跨 rank 默认通过每个本地 step 的主模型/draft 两次 DP AllReduce 同步区间匹配：验证源码和父子链、同一 DP 组、可比较的主机时钟、两阶段共同正重叠、相互唯一及执行顺序。不使用结束时间差窗口，也不按编号或最少 step 数硬配；同步匹配不改变 NPU 事件归属或校准 NPU 时钟。显式共同标识和用户确认映射仍可使用；需要沿用已确认范围时按实际 canonical ID 写入映射，不能将人工确认延伸到范围外。自动算法验收时不把人工映射作为输入，只将它用作独立对照。
- 源码/配置契约、trace 直接证据、动态重建和未采集信息分开。`decode_path` 不证明请求 token 阶段、接受数或已排除 warmup；`role_verified` 不证明成员完整性。旧 artifact、变更源码与配置必须重验。
- 设备侧执行耗时、设备活动时间、算子累计执行时间、主机侧 execute→output 耗时分开；嵌套与重叠不能相加当端到端延迟，host/device 同屏不证明时钟校准。通信累计时间不等于可消除等待。
- 缺失值保留为空；占比注明事件集和分母。整卡利用率需要已确认的计数器语义；估算和实测分列。提出优化建议时，列出证据与验证方法，判断关键路径还需依赖关系。

- 默认热点和跨 Rank/层统计使用名称及输入/输出 Shape、Dtype、Format 变体；stream/task ID 仍是局部证据，不参与跨 Rank 变体身份。签名缺失单列，不与已知签名合并。单 rank `operators` 保留按名称的兼容明细，新热点使用 `hotspots` 和 `report_hotspots.csv`；旧报告名称聚合标为 legacy，不宣称具备变体对比证据。
- 模型入口输入由已核验的调用链、参数用途和入口算子签名共同确定，已取得的输入逐项展示，不因缺少部分参数而保留整行 `[]`。执行 token 位置数、有效 token 数、padding 数、请求上下文长度和实际输出 token 数分列；计数规则见[入口张量提取](references/data-sources.md#模型入口张量与-token-计数)。
- 报告自动接入已核验调用链的 Host 输入准备、输出返回及 NPU 阶段活动时间；输出等待与处理分列。任务覆盖、KV 消费张量及缺项清单的当前支持范围见[数据来源与入口输入](references/data-sources.md#自动阶段与设备覆盖核验)。未支持的模型/源码保留关联缺口，不仅凭函数或算子名称套用阶段。
- 前端 Trace / 数据库补充证据见[原始补充来源](references/data-sources.md#前端-trace-与-profiler-数据库)。先使用已记录的调用、字段和表状态；命名调用不转成业务 token 数，原始时间域不与 NPU 强对齐。数据库主文件与 WAL 一起核验；历史报告缺少新模块时运行 `sources` 单独查看，不能声称已重新生成旧报告。
- `report` 和 `multi-rank` 自动写入 `summary.json`。有界样例不是全量证据，完整指标与事件仍链接原报告。需要候选诊断时单独运行 `diagnose`；阈值是可配置的调查触发条件，不是通用硬件极限，也不输出已确认根因或预计加速比。该诊断入口不提供跨运行 A/B 比较。减层外推与跨 case 专题使用上文的外推入口。
- 原始数据、运行源码和配置只读；不在可提交样例里复制敏感路径、凭据或未脱敏数据。用户启动脚本作为本次配置依据，不因日志缺失否定它；明确冲突须指出具体参数与证据。

## 成功标准

交付用户选定的任务。核对产物间的 trace digest、rank 命名空间、canonical IDs 和事件成员；用明细检查边界、区间并集与分母。记录缺链、冲突、未测量项、排除原因，以及本次退出码和验证结果。

正式报告交付前核对：已展示已知配置；相关缺项和冲突均已回答、明确无法提供或获用户允许保留；报告使用的条件与本次答复一致。配置齐备时记录无需提问；不能把自动审批记录当作配置确认。

默认分享包也属于交付验收：确认 `export` 退出码为 0、ZIP 与同名 `.validation.json` 存在且依赖/CRC/内容哈希检查通过；回复提供包链接、大小和解压打开说明。用户明确选择不导出时记录该选择。导出核验不代替原始数据与浏览器验收。

提供产物链接和复现命令，注明解释器与规则版本、输入哈希、配置、筛选范围及输出目录。新分析从原始输入重跑；间隙刷新使用报告中保存的审计证据，并注明证据范围。另选新目录，用相同输入和配置重跑，核对数值、ID、成员和统计范围，环境路径差异另列。分别记录本次静态检查、浏览器检查和查看器验证结果。
