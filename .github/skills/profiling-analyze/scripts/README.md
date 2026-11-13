# Python 分析入口

## 减层 / TopK / EP 外推

原始采样使用 `ep-extrapolate --cases <归档schema2配置> --engine-root <ascend-ep-extrapolator本地目录> --output <新目录>`，可选 `--workers`、`--parallel case|rank`、`--comm-reference` 和 `--title`。生成 `native/` 原生 JSON/CSV、`analysis.log`、`analysis_provenance.json` 及 `report/workload_report.html`。

仅重绘已有结果使用 `ep-report --input <model_architecture_report.json> --output <新目录>`，可选 `--title`。报告直接消费 JSON，以专题图表、明细及 KaTeX 呈现结果。输入配置、归档版本、物理卡 / 逻辑 NPU、三种场景与验收见[外推工作流](../references/ep-extrapolation.md)。

## MFU 公式补算

已有设备报告使用 `python -m profiling_analyze estimate-mfu --input <报告目录>` 增加 Shape FLOPs 和 MFU 估算；同时提供已确认的 `--runtime-root`、`--runtime-script` 可启用源码匹配的 DSpark force-EPLB 场景。原地更新派生页面数据，保留原始耗时和事件成员，写出 `mfu_estimates.json`、`mfu_validation.json`。默认设备模板也自动计算受支持的矩阵 Shape 子集。公式、覆盖率与适用条件见[MFU 估算](../references/mfu-estimation.md)，完成后重新导出分享包。

## 分享包导出

报告核验完成后，逐份使用正式 `export` CLI 导出已有报告，每份一个 ZIP。该命令不读取原始 trace、不重新分析，也不发送文件。

```powershell
python -m profiling_analyze export --input D:/work/outputs/reports/case-a --output D:/work/outputs/deliverables/Model_decode_BS4_Ascend-950DT_profiling_20261101_183117.zip
python -m profiling_analyze export --input D:/work/outputs/reports/case-b --output D:/work/outputs/deliverables/Model_decode_BS8_Ascend-950DT_profiling_20261101_191034.zip
python -m profiling_analyze export --input D:/work/outputs/reports/case-a --mode full --output D:/work/outputs/deliverables/full/Model_decode_BS4_Ascend-950DT_profiling_20261101_183117.zip
```

默认 `share` 保留页面依赖、全部 `assets/` / `data/` 和链接附件；`full` 归档报告目录全部文件。输出必须是输入目录外的新 `profiling_*.zip`。保留报告命名 HTML，附打开说明和文件哈希清单，解压后直接打开报告；不生成统一入口。验证链接、动态 Rank 文件、ZIP CRC 与内容哈希，并写出同名 `.validation.json`。缺依赖或链接越界时退出 2；原报告只读。完整选择规则和交付步骤见[交付规则](../references/delivery.md#正式报告的分享包导出)。

## 设备结构报告

缺少 Host Python 调用链时，可使用正式 `device-report`。当前仅支持已确认的 DeepSeek V4 + DSpark、TP=1、Target graph、Draft eager，正整数 Target/Draft 层数及匹配审查哈希的源码。条件不符时明确拒绝，不默认选择 DSpark。

```json
{
  "schema_version": 1,
  "adapter": "deepseek_v4_dspark_device_v1",
  "test_conditions": "conditions.json",
  "source_root": "D:/runtime/code/10t",
  "ranks": [
    {"rank_id": 0, "profile": "D:/captures/rank0/ASCEND_PROFILER_OUTPUT"},
    {"rank_id": 8, "profile": "D:/captures/rank8/ASCEND_PROFILER_OUTPUT"}
  ]
}
```

相对路径基于 manifest。`source_root` 下应有 `vllm-ascend/vllm_ascend`；测试条件包含实际 `models.target`、`speculation.enabled/method/draft_layers`、`execution.target_mode="graph"`、`execution.draft_mode="eager"`、`deployment.tp=1`。可用 `communication_config` 指定现有通信规则 JSON。先按调用者确认清单收集，示例中的 Rank/路径不作为默认。

```powershell
python -m profiling_analyze device-report --manifest D:/work/inputs/device-manifest.json --output D:/work/outputs/reports/device-run
```

生成四章 `workload_report.html`、`report_data.json`、`report_validation.json`、`summary.json`，以及每 Rank 的 `device_attribution.json`、完整 `device_events.csv`/`kernels.csv`、`cycles.csv`、`phases.csv`、`layers.csv`、`operators.csv`、补充来源与核验文件。设备周期是结构推定，不是 CPU Step；真实时间线包含其他活动和 Free，未归属任务保留。没有共同标识/时钟时各 Rank 独立展示。资源比例、业务指标缺项留空，不加载默认硬件峰值；全导出统计与默认排除首周期的均值分开。

该入口的设备 artifact 不传给旧 `--associations`；其摘要直接查看生成的 `summary.json`。不同源码/模型/并行模式需先增加适配与测试，不能修改已有 artifact 绕过校验。

页面包括周期趋势、阶段及 Stream Tracing、Top 算子/Pareto、逐层耗时与热力图、层内 Tracing 和 PMU 原值统计。各 Rank 的 `visual_data.js`、`visual_metadata.json` 从本报告 CSV 生成并核对内容哈希，保留完整报告目录以便离线加载。页面支持点击周期/层、时间线缩放、任务详情及当前任务的 Chrome Trace JSON 导出。PMU 原值均值不代表整卡利用率，缺测图表说明另列。

整体耗时总览支持选择多个 Rank 和本地周期编号范围，统计阶段均值、P50/P95、极值、CV、时间占比及有效样本数，并从最大值下钻到原始 Rank/周期。默认汇总导出为 `overview_default.json`、`overview_default.csv`（时间字段单位 ns）；逐周期依据为 `overview_records.json`。每 Rank 的缓存 `overview_records.json` 同时校验周期统计及任务 CSV 哈希。连续区间 Free 包含周期间隔，与周期内 Free 分列。跨卡未对齐时仅汇总局部周期样本分布。

投机解码场景面板支持 S、整体接受率 r、Batch A、目标 TPOT x 和每轮间隔的可编辑估算。时间可采用明确标识的设备启动间隔代理或手动输入；S=8/r=0.6 在缺少对应配置时只作为公式示例。默认场景存入 `speculation_scenario.json`，下载当前总览时附带页面参数、来源和结果。TPOT 单位为 ms/token、吞吐为 token/s；不写入业务实测字段。

公式采用随报告打包的 KaTeX 渲染，资源位于 `assets/katex-0.19.1/`。保留整个报告目录即可离线显示；无需在分析环境安装额外 Python 包或在查看时访问 CDN。第三方资源的许可证和来源记录随资源保留。

## 现有 CPU 关联入口

先记录调用 Skill 前的用户工作目录，并按 [Skill 路径规则](../SKILL.md#定位与执行)确定产物位置。以下 `D:\analysis-output\` 是用户结果目录的绝对路径示例，运行前替换为用户指定位置或原工作目录下的 `outputs/`；不能替换为 Skill 安装目录。输入、manifest、已有产物及缓存路径同样先解析成绝对路径，再切换执行目录。支持 `--cache-dir` 的命令可显式指定该结果目录下的 `.profiling-cache/`。

轻量盘点、预建索引、摘要和候选诊断使用正式 CLI：

```powershell
python -m profiling_analyze inventory --profile D:\data\profiles
python -m profiling_analyze sources --profile D:\data\profiles --output D:\analysis-output\capture-sources-new
python -m profiling_analyze index --profile D:\data\ASCEND_PROFILER_OUTPUT --output D:\analysis-output\index-new
python -m profiling_analyze steps --profile D:\data\ASCEND_PROFILER_OUTPUT --trace-index D:\analysis-output\index-new\trace.sqlite3 --output D:\analysis-output\steps-new
python -m profiling_analyze summary --input D:\analysis-output\workload\report_data.json --top 10
python -m profiling_analyze diagnose --input D:\analysis-output\workload --output D:\analysis-output\candidates-new
```

`inventory`、`summary`、`diagnose` 不传 `--output` 时只向 stdout 输出 JSON，传入时写入新目录。盘点不加载完整 trace，不证明采集完整。所有原始 trace 分析 CLI 默认使用输出父目录的 `.profiling-cache/`，跨命令可用 `--cache-dir` 指定共享缓存；缓存不代替原始数据，复用时仍验证内容 SHA256。候选诊断可调整 `--gap-ratio`、`--rank-ratio`、`--min-calls`，输出包含替代解释、缺失证据和验证方法，不自动改写报告。完整说明见仓库 README 的“热点、盘点、摘要与磁盘索引”。

运行环境统一见 [Skill 使用依赖](../SKILL.md#使用依赖)。实现位于仓库根目录 `profiling_analyze` 包，不在 Skill 目录复制脚本。在仓库根目录执行（将示例路径替换为真实输入，PowerShell 可将 python 替换为 `& $python`）。

`sources` 必须指定新输出目录，完整解析已发现的前端 trace、profiler 数据库和同目录 MC2 文件证据，输出 `capture_sources.html`、来源索引与逐目录 CSV/JSON。它不重新计算 canonical Step，也不需要补充模型或硬件配置。`report` / `multi-rank` 自动接入同样模块；历史报告可先用独立来源页查看。详细范围见[前端 Trace 与 profiler 数据库](../references/data-sources.md#前端-trace-与-profiler-数据库)。

新分析使用一个不存在或为空的独立输出目录，以下以 `D:\analysis-output\run-new` 为例。按任务选择命令，后续命令复用本次产物；Top20 先生成 `stages`。已有报告刷新按 SKILL.md 的刷新入口执行。

```powershell
python -m profiling_analyze steps --profile D:\data\ASCEND_PROFILER_OUTPUT --rank-id rank0 --output D:\analysis-output\run-new\steps
python -m profiling_analyze timeline --profile D:\data\ASCEND_PROFILER_OUTPUT --associations D:\analysis-output\run-new\steps\step_attribution.json --output D:\analysis-output\run-new\timeline
python -m profiling_analyze stages --profile D:\data\ASCEND_PROFILER_OUTPUT --config D:\model\config.json --associations D:\analysis-output\run-new\steps\step_attribution.json --output D:\analysis-output\run-new\stages
python -m profiling_analyze copies --profile D:\data\ASCEND_PROFILER_OUTPUT --associations D:\analysis-output\run-new\steps\step_attribution.json --output D:\analysis-output\run-new\copies
python -m profiling_analyze communication --profile D:\data\ASCEND_PROFILER_OUTPUT --associations D:\analysis-output\run-new\steps\step_attribution.json --output D:\analysis-output\run-new\communication
python -m profiling_analyze top --input D:\analysis-output\run-new\stages --output D:\analysis-output\run-new\top
python -m profiling_analyze report --profile D:\data\ASCEND_PROFILER_OUTPUT --associations D:\analysis-output\run-new\steps\step_attribution.json --output D:\analysis-output\run-new\workload
python -m unittest discover -s tests -v
```

若用户已确认运行源码/配置，用下面的命令替换上面的 steps 命令，生成本次带源码契约的 steps（仅对已审查源码指纹和对应 trace 条件确认语义）：

```powershell
python -m profiling_analyze steps --profile D:\data\ASCEND_PROFILER_OUTPUT --rank-id rank0 --runtime-root D:\runtime --runtime-script D:\runtime\run.sh --runtime-config D:\runtime\model\config.json --output D:\analysis-output\run-new\steps
```

同时提供三个 runtime 选项。分析器只读解析启动脚本，并在 `runtime_evidence.json` 中记录用户确认、源码哈希、配置和逐轮判定。未提供 runtime 时保留未确认语义；源码变化后重新核验。

`report --template workload` 是正式离线工作负载报告入口，默认首轮单独保留、概览排除首轮。需要 trace 和 kernel CSV，不依赖阶段CSV子集或旧报告目录；带 runtime 的 artifact 继续重验源码。支持三个 runtime 参数从原始数据构建，或通过 `--associations` 使用本次新建的 artifact，二者不重复覆盖已确认契约。

Agent 调用 `report` 或 `multi-rank` 前先完成[正式报告配置收集](../SKILL.md#正式报告流程)，不能以 CLI 参数可省略为由跳过询问。直接运行 Python CLI 没有聊天表单，集中提问由 Agent 完成。

新增数据来源的分析流程见[数据来源与入口输入](../references/data-sources.md)。根据所选命令的实现和产物确认接入状态，不将 `report` 的补充解析能力推广到所有 trace 命令，也不添加未实现的 CLI 选项。入口执行张量由源码、canonical 归属和 kernel 签名核查；逐 step Host/Free 仍需对应范围与关联证据。

当前 `report` / `multi-rank` 已自动读取上述三类 CSV，无需额外参数；`inventory` 检查其表头。报告输出 `supplementary_data.json` 和入口、Host 算子、API、导出器 Free 的 CSV，多 rank 明细在 `ranks/<rank>/` 下。原导出汇总与共同有效 step 统计分列。入口适配器当前仅覆盖源码哈希通过的 DeepSeek V4 TP=1 Cast→Embedding 路径；不满足时保留明确缺口。已关联图下发 API 会进入逐 step Host 下发统计，导出器 Free 不自动填入逐 step NPU Free。

此外自动读取 `task_time.csv` 及 `PROF*/device_*/info.json.*`。新增阶段、设备任务覆盖、KV 消费张量和缺项清单写入同一补充 JSON，并导出 `phase_samples.csv`、`device_gaps.csv`、`kv_tensors.csv`、`missing_data.csv`。`inventory` 增加任务 CSV 表头，`summary` 包含阶段数值、覆盖结果、元数据、KV 有界样例和缺项原因；无需新增命令参数。具体算法与支持边界见[自动阶段与设备覆盖核验](../references/data-sources.md#自动阶段与设备覆盖核验)。

若 `multi-rank` 已完成所有 Rank 快照，随后在汇总/导出阶段中断，可使用相同命令及输出目录并追加 `--resume`。此模式核验 manifest、选项、原始输入、Rank 快照、运行源码与补充来源，之后只恢复汇总/导出。任何快照缺失或哈希变化均拒绝；输入或分析规则改变时仍在新目录重跑。资源聚合只保留必要投影，避免同时持有各 Rank 的重复层明细。恢复过程不记为一次新的原始 trace 解析。

将用户提供的测试条件和静态模型接入报告：

```powershell
python -m profiling_analyze report --profile D:\data\ASCEND_PROFILER_OUTPUT --test-conditions D:\benchmark\test-conditions.json --model-config D:\benchmark\config.json --output D:\analysis-output\run-new\workload
```

测试条件 schema 见[模板](../../../../configs/test-conditions.example.json)。`models.target` 可嵌入 Target 配置，`models.draft` 可嵌入 Draft 配置；非空 `models.target` 与 `--model-config` 冲突时先核对来源。模型配置支持 dummy load，不要求权重文件；也不替代三个 runtime 参数的源码证据。多 rank 在 manifest 中填写 `test_conditions`、`model_config` 路径，相对路径基于 manifest 所在目录。

用户给出型号后，Agent 先按[硬件规格主动查询](../references/hardware-specifications.md)查官方资料并匹配本次核数/SKU，不要求用户逐项提供 TFLOPS、容量或带宽。只有未解决的实机档位/选项和非匹配默认假设才纳入提问。公开规格写入 `hardware.performance`；`--hardware-config D:\config\hardware.json` 的估算 schema 所需字段齐备后再使用，不以默认值填补缺项。DV200 默认假设仍需明确适用确认。通信事件匹配规则可用 `--communication-config` 配置。输出 `workload_report.html`、`test_conditions.json`、`report_data.json`、`report_views.csv`、`report_operators.csv`、`report_signatures.csv`、`report_kernels.csv`、`report_validation.json`、`run_parameters.md` 和配套 timeline/association 目录；所有输出必须位于新的独立目录。

通信事件匹配规则可选 `--communication-config .\configs\communication-exclude-gloo.json`；省略保持默认。完整 JSON v1 契约、内置 id 和自定义示例见根 README 与 configs。先选配置，对实际事件用 `from profiling_analyze.communication_rules import load_config`，再 `load_config(path).match(event)` 预览命中；无单独 preview CLI，不得擅加未知规则。检查 metadata 的 effective_config/config_hash/rule_hit_counts/未分类摘要和明细 matched_rule_id/rule_source/exclusion_reason；摘要有界且非精确 Top-N。规则通用化不意味着通用 profiler。跨 rank 分析从原始数据运行 `python -m profiling_analyze multi-rank --manifest inputs.json --output D:/analysis-output/run-new`，详见[多 rank 流程](../references/multi-rank.md)。先逐 rank 识别，再映射、筛选、统计；不按局部序号自动对齐。旧 `rank_overview` 入口仅用于已有报告的显式映射兼容。

各 trace 命令可选 `--associations D:\analysis-output\run-new\steps\step_attribution.json`，仅指向本次新建的 artifact，按完整 trace 验证后共用 CPU/device/event IDs；省略则从原始 trace 自动构建。top 仅使用本次生成的阶段结果及其 artifact。`steps` 不依赖 config 或 kernel CSV，缺链与截断保留 unknown/conflict。copies CLI 不输出未经验证的跨时钟耗时；communication FIFO 覆盖仍单列，不能当作因果归属。

逐 step 通信优先查看 `step_communication_report.html` 与对应 `step_communication_summary.csv`，按设备时钟域解释分母；旧 `communication_report.html` 是 FIFO 窗口覆盖对照。逐 step 算子优先查看 `step_operator_report.html`、`step_operator_top20.csv` 和 `step_operator_signature_summary.csv`，分母仅为纳入的唯一阶段算子累计执行时间。两者均附独立 metadata 说明输入、覆盖范围、排除项或 unavailable 原因。

`timeline` 默认展示全部 canonical steps，支持 `--step rank0:execute:000 --step rank0:execute:001` 选择轮次，仍读取完整 trace 并验证 association。打开生成的 `timeline.html` 查看离线泳道，`timeline_trace.json` 使用微秒 Trace Event 格式，文件及 JSON 解析后的文本均为 ASCII：新增标签用英文，其他非 ASCII 原文以可逆字面转义显示，HTML/CSV 保留中文。仅文件级 Unicode 转义不能规避 MindStudio 8.3.0 内部转码问题；已对该版本独立解析服务实测导入与 Slice Detail 响应。可导入 MindStudio Insight 的 JSON 时间线视图；保留原始绝对 ns 与 canonical IDs，GUI 导入兼容性需在具体版本实测，不等同于完整 Ascend profiler 工程。图内未观测到的阶段不补造，推定边界和 host/device 时钟限制需一并阅读。

`stages` 可传 `--main-stream`。输出目录必须空或不存在，且与输入分离。仅支持既有 Ascend 事件/CSV schema；CSV 和 JSON 均本地生成，timeline、通信与逐 step 算子统计另有离线 HTML。单位、输出表和解释边界见 [根 README](../../../../README.md)。原始数据只读；只有 inventory 递归发现目录，正式多 rank 分析使用 manifest。Trace CLI 完整流式建索引，关联模型与报告仍需工作内存。

用户已确认每 rank 的 bs 分析假设时，向本次 `report` 命令传入 `--batch-size <正整数>`；例如已确认 bs=4 时传 `--batch-size 4`。该值写入报告“分析方法与采集上下文”、JSON 和参数表，标注分析假设；不从调度上限自动推断。draft 投机步数展示为 `num_speculative_tokens + 1`（含 bonus token）。

`multi-rank` 的跨 rank 部分统计时延和四类资源；各 rank 资源使用自身的完整 kernel CSV 和已确认的硬件规格/假设，沿用相同共同有效 step。主报告另保留参考 rank 的算子和流水明细。缺少 CSV 的 rank 资源保持缺失，并显示有效 rank 数；不能把仅时延页面作为完整报告交付。完整原始 trace 按 rank 顺序解析。默认采用 main/draft DP AllReduce 区间匹配，源码、调用链、DP 组、主机时钟、共同重叠、唯一性和顺序均须通过校验；不需要共同 key 或人工映射。显式 `alignment_mapping` 仍兼容。旧的 `timestamp_candidates: true` 和非空 `sync_tolerance_ns` 已移除，使用时会报迁移提示。输出包括 `synchronization_contexts.json`，正式统计为空时仍交付具体缺口。

已有多 rank 报告补算资源使用 `python -m profiling_analyze.rank_resources --report <报告目录>`，从原始 trace/CSV 重算，沿用已确认的映射、筛选和硬件配置，刷新资源统计 JSON/CSV 与报告。

已有多 rank 报告补算算子使用 `python -m profiling_analyze.rank_operators --report <报告目录>`。从原始 trace 索引和 CSV 重算变体累计时间和次数，复用共同有效 step；Pareto 支持各卡累计之和/每卡平均切换，变体签名跨 Rank 保留，流水和资源细节仍提供参考 rank 明细。
