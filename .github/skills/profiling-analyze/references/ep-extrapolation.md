# 减层实测到全层模型的外推

用户要求根据 profiling 估算 TopK、EP / 节点和层数变化，或生成多 BS / 投机参数的交互对照报告时使用本流程。普通设备周期报告的配置收集与归属规则继续由各自入口负责。

## 实现与入口

新采样分析和要求重新计算时，从真实 profiling 输入执行 `ep-extrapolate`，交付本次原始解析生成的报告。Excel 是可选展示产物，报告的实测基线和外推参考来自本次解析结果。`ep-report` 用于已有原生结果的重绘，说明其解析批次和来源。将历史 Excel 转为 HTML 时明确该产物的数据链路，完成真实采样运行后再交付为本次 profiling 外推报告。合成输入仅用于程序验证。

统计引擎来自调用者指定的 [ascend-ep-extrapolator](https://github.com/hanyu-ux/ascend-ep-extrapolator)。已核对版本为 [66d71bfb67813bb71e8707d80f63fab56430c9d4](https://github.com/hanyu-ux/ascend-ep-extrapolator/tree/66d71bfb67813bb71e8707d80f63fab56430c9d4)，解析版本由输出 JSON 的 `profile_version` 记录。Skill 内的 `profiling_analyze.extrapolation_report` 调用该引擎并消费其原生 JSON，生成专题 HTML。

本地引擎入口为 `profile_ep128.py`，优先使用调用者已有 checkout。首次缺少时，将该提交的解析脚本、配置示例与实际通信参考下载到用户工作目录下的工具目录，并记录提交及文件哈希。Git 代理失败时可使用已连接的 GitHub 文件读取工具按该提交获取。用户另需 Excel 时可同时取得归档的 `build_ep128_leadership_excel.py` 和 `ep128_xlsx_writer.py`；当前专题入口直接消费 JSON。Skill 发布包包含报告实现和离线 KaTeX，引擎 checkout 通过 `--engine-root` 显式指定。

```powershell
python -m profiling_analyze ep-extrapolate --cases D:/work/inputs/cases.json --engine-root D:/work/tools/ascend-ep-extrapolator --output D:/work/outputs/reports/ep-run --workers 1
```

已有原生结果仅改版或重绘时使用：

```powershell
python -m profiling_analyze ep-report --input D:/work/outputs/reports/ep-run/native/model_architecture_report.json --output D:/work/outputs/reports/ep-redraw
```

`ep-extrapolate` 写入 `native/` 统计结果、可持续查看的 `analysis.log`、包含实际命令和脚本哈希的 `analysis_provenance.json`，最终入口为 `report/workload_report.html`。引擎失败时保留日志并以非零状态结束。`ep-report` 读取已有 JSON 及其同目录显式声明的 `round_estimates.csv`、`compute_evidence.csv`，保留完整逐轮外推和 GMM 证据；附件缺失时在复核记录中说明，其他已存在数据可继续展示。两个入口均使用新的输出目录，输入及引擎源码保持只读。CLI 未自动执行浏览器验收。

报告命名入口记录在 `report_presentation.json`，`workload_report.html` 保留兼容入口。单组优先使用源压缩包主体并加 `_ext`；多组总览使用模型、Batch 范围、S 列表、源/目标 EP 和 `_ext`，例如 `10t_bs4-24_s7-9-15_ep16-128_ext.html`。源包名来自 `config.source_conditions.case` 或 case 配置中的声明，索引保留源包主体。导出时读取命名入口和同名 ZIP，无需在名字中额外加入 profiling 字样。

## 配置与源证据

用户提供压缩包目录时，先枚举该目录当前存在的源包，建立本次 case 清单。解压目录和旧 manifest 是缓存与历史记录，本次入选范围由当前源包清单及用户的显式选择决定。复用解压缓存时按压缩包名称、压缩包 SHA256、提取记录和 CSV SHA256 校验归属。用户删除源包后，相应缓存作为历史资料保存。

已由调用者确认含义的文件名参数与同次配置交叉核对，保留 BS、S 和 API server count。旧条件 JSON 的空字段需结合本次源证据补齐。案例名称采用完整源包主体，来源说明同时呈现源包目录、文件及哈希，实际 CSV 路径列在来源复核记录中。

多组外推报告在全部 case 均有已确认 API 参数时，将 API 值写入文件名，例如 `10t_bs4-16_s9-15_api2_ep16-128_ext.html`。 全部 case 使用同一显式接受率时，文件名同时保留 `accrate`，例如 `10t_bs4_s7-9-15_api2_accrate0.55_ep16-128_ext.html`。

当前目录全选任务可在 cases manifest 中声明 `source_scope`，包含 `root`、`pattern`、`selection="all_archives"` 和 `{case,path,sha256}` 源包清单。`ep-extrapolate` 在解析前后核对目录清单和源包哈希，并把快照写入 `analysis_provenance.json`。清单变化时重新建立本次输入。直接提供 CSV 的任务沿用其显式输入清单。

1. 从原始导出、用户配置及当前会话读取采样与目标模型，沿用已确认的条件。配置沿用归档仓库的 schema 2，包含 `sample_model`、`target_model`、`defaults`、`cases` 和可选的 `communication_reference`。静态模型可通过 JSON 路径引用。
   manifest 内相对路径以 cases JSON 所在目录为基准。移动归档示例后，重新解析模型、采样和通信参考路径；可用 `--comm-reference <归档目录>/data/communication-reference.csv` 显式指定随仓真实参考。
2. 每个 case 指向本次实际采集的 kernel CSV / Rank 目录，填写每 DP `bs`、`num_speculative_tokens`、SAL / Neff 或接受率、`trim_rounds`、`with_stack`、投机方法、EP、DP、物理卡、每卡参与芯片数和节点内参与 Rank 数。裁剪规则以实际配置为准。示例的 trim、模型深度或接受率不替代已有用户答复。
3. 当前引擎测量契约为源 8 主层＋3 草稿层、草稿单趟前向。模型 `compress_ratios` 覆盖源主/草稿，各目标角色提供完整 Attention 配置序列。目标主模型保留源类别前缀并在尾部追加 normal 路由层，草稿深度保持源配置。H / MoE 中间维度、量化及本地专家数须满足该引擎的形状兼容检查。
4. EP、DP、物理卡与逻辑 NPU 分别配置。逻辑预算为物理卡数×每卡参与芯片数。报告的节点参数指 EP 组扩展；DP 与物理卡数在交互面板独立输入，单卡吞吐按物理卡分母计算。
   DP 与物理卡输入用于固定周期假设下的吞吐换算及预算核验。改变 DP 所带来的 token 分布、调度和内核工作量变化需要对应采样或进一步模型依据。
5. 先执行归档入口的 `--list-inputs` 可检查显式 Rank / 文件清单。原始 CSV 中的时间、完整签名、去重身份及边界由引擎解析。HC 周期采用相邻主0首 HCPre 起点定义，主0从参考均值排除时仍计入源周期。

接受率使用 `SAL=(1+S)×r`，表示含 bonus 的有效输出比例。直接提供 SAL / Neff 时保留其声明来源。旧 JSON 的历史口径依据原档案读取；重新统计时依照引擎的显式迁移校验，避免悄然改变输出量。

## 估算与不确定项

- **GroupMatMul** 单独选择按角色 TopK 比例外推或沿用实测。范围为 Dispatch / Combine 之间已识别的具名路由 GMM 子集，独立激活等成本留在源层区间。
- **方法一 · 跨节点份额外推** 使用归档 `traffic_scope` 对应的逻辑远端份额比，计入角色 TopK，并对每次目标 Dispatch、Combine 分别加 14 μs。`interhost` 的份额为 `1−ranks_per_node/EP`，`remote/all_remote` 的本地基数为 1；`intranode` 样本仅支持相同 EP。
- **方法二 · 历史通信比值外推** 按同 BS 的 send / return 分别计算比值并计入负载形状倍率。当前归档引擎支持 EP16→EP128，EP16 来自三点 log₂ OLS，EP128 使用原参考值，额外调用开销为 0。缺少匹配参考、拟合非正或超出该转移范围时标不可用，并保留原因。
- **沿用实测耗时** 对应原生 `method3`。目标单层 D/C 使用源类别参考均值，GroupMatMul 由独立选项控制。目标通信累计量仍由目标层数汇总。

各目标层只追加 D/C/GMM 的变化量。完整周期由目标层区间、源内部衔接、追加层的参考衔接及一次源轮次剩余 U 闭合。先按保留的完整源周期均值选择共同 Rank，各方法共用该 Rank；覆盖范围限于已采集 Rank。

GMM 缺测保留为空。TopK 相同时可保留零计算增量，改变 TopK 则该计算增量不可用。源算子累计、阶段跨度和周期区间有各自分母，图表与明细保持原有重叠和父子包含关系。

## 报告与验收

本专题以原 Excel 功能迁移和当前会话明确追加的图表需求为范围。原始逐轮记录用于计算与复核，页面图表按这份功能清单组织。

| 功能范围 | 需求来源 |
| --- | --- |
| 参数外推、BS / S 趋势、两种通信估算方法 | Excel 的估算总览、源采样基线、方法1估算、方法2估算 |
| 层与组件、阶段分解、通信参考、公式及复核 | Excel 的层与组件实测、时间账本、通信参考原表、公式与假设、复核记录 |
| 沿用实测 case、跨 profiling 总览、平均每层增量口径 | 当前会话中用户明确提出的功能与修正 |
| Top 20、资源热力图、资源贡献图、算子占比百分数及布局调整 | 当前会话中用户明确追加的图表需求 |

专题报告使用主题明细与固定目录，包含源周期 / Rank、层与算子、阶段 / U、外推、通信参考、测试条件和来源复核。归档明细使用解析时的配置，与顶部交互参数分开标注。原始 PMU、成员与示例记录归入来源复核，保留模型角色、层号、周期、算子及可展开的原生 JSON 位置。数据直接来自原生 JSON，主入口无 Excel 单元格浏览器。公式与变量采用随包 KaTeX。下拉项、图例、公式标题和导出统一使用上述方法名称与序号。

参数趋势采用紧凑图组，两个面板分别配置固定 Batch / S、API 和采样条件。同一采样条件及 API 的系列分别连线，重复横坐标仅影响该系列。仅一档数据时展示观测点。阶段与参数对照由交互图统一展示，完整字段继续保留在主题明细中。

“各基线的全层外推”使用两个独立面板。固定 BS 面板同时展示完整周期、TPOT、单物理卡吞吐、GroupMatMul、Dispatch、Combine 随 S 的六项趋势，固定 S 面板同时展示相同六项指标随 Batch 的趋势。每个面板的 BS / S、API 与采样条件筛选只更新本面板，控件放在该面板标题下，并标明作用于下方六张图。全部指标直接展示。

每项趋势使用独立图表，横轴明确标出投机步长 S、每 DP Batch 或 TopK，显示实际采样档位。图例位于各图标题下方。算子趋势按面板所选的主模型 HCA / CSA 或草稿 SWA 展示平均每层耗时，单位为 ms/层。GMM 的通信 case 同值系列合并展示其独立计算方法。

所有折线图与柱形图显示坐标轴线、刻度、轴名称和单位。横向 Top 20 的纵轴为算子，底部横轴为耗时，右侧展示耗时和算子占比百分数。阶段柱形图的横轴为平均每层耗时、纵轴为阶段。资源贡献图从0起，根据当前显示的各流水线最大贡献值自适应横轴上限并留出余量，纵轴为算子。资源热力图标明流水线列、算子行和实测活动占比色阶。小数刻度根据数据量级显示有效数字。

“算子与阶段分析”的四张图采用单列顺序展示。耗时口径控件作用于 Top 20 和算子明细。目标同类层累计估计按每层算子成本估计乘目标同类层数，源实测参考层平均耗时按参考层与保留周期求平均。阶段图显示源/目标平均每层成本，资源图使用同一实测范围的 PMU。控件旁显示当前层类别、目标层数和口径解释。

源减层实测 Duration 与目标全层估计 Duration 分别标明层数，仅报告各自绝对值。报告及 CSV 的增加 ms、增加百分比仅用于同角色、同层类别的 GMM / Dispatch / Combine 平均每层参考。各基线和三个通信 case 的对照表均使用此口径，公式采用平均每层算子时间为分母。

外推算子表之后提供 Top 20 耗时、拆阶段柱形图、实测资源热力图和实测资源贡献图。算子分摊需与各角色 / Attention 类别的源 GMM、Dispatch、Combine 参考值闭合，无法归属到签名的增量明确列出。资源图使用所选源 Rank 的参考层完整调用，重新核验原始 CSV 哈希，并复用设备实测模板的 `pmu_metrics`，保留对应核周期加权活动占比及独立流水线资源时间。资源图标明“实测资源值”，在目标视图下沿用同一实测值。缺失或哈希冲突时显示不可用。算子占比为单算子耗时除以当前范围全部算子累计耗时，分母与周期墙钟分列。实测与外推 Top 20 均在右侧展示百分数，耗时和百分数之间使用间距。实测结果汇总位于公式之前。

先复核归档各 case 的选中 Rank、源周期、类型均值、目标类别数、三种方法默认结果、周期闭合、TPOT 和物理卡吞吐，再检查交互输入。不同硬件/模型/并行/采样契约的曲线分别成组。缺失组合断线，重复横坐标保留记录并跳过歧义曲线。各 S 保留自身 Neff。

核验原始文件哈希、命令退出码、失败 case、不可用方法原因与本次结果范围。使用新目录重绘应保持案例、成员、数值和输入哈希一致，生成时间、绝对输出路径等环境信息另列。合成 fixture 验证数值与状态传播，真实性能结论需要实际采样。

归档解析器通过退出码1表示部分 case 失败或方法覆盖不足。已导出有效原生结果时，Skill 生成标记为 `PARTIAL` 的报告，保留原始退出码、失败清单和有效实测。其他异常退出或未产生有效原生 JSON 时停止并保留日志。当前 HC 边界依赖 MoeDistributeDispatch / Combine 标记，AllGather / ReduceScatter 路径需要对应的边界解析支持，失败组在报告中明示。

浏览器检查固定目录、独立方法选择、TopK / 节点 / 层数 / DP / 物理卡联动、不可用状态、BS/S 曲线、主题筛选、完整明细和 KaTeX。只验证支持的浏览器访问方式，工具限制单独记录。

使用现有 `export` 打包专题入口，可直接指定 `report/workload_report.html`，无需改动原始导出器。单文件 HTML 内含数据、脚本、字体；用户要求分享包时按[交付规则](delivery.md)导出、解压及校验。

“当前基线”的三个通信场景 CSV 仅导出所选基线。各基线对照 CSV 导出全部基线。算子 CSV 按当前视图标明累计 ms 或 ms/参考层。方法不可用时，周期、层区间及阶段合计同步标为不可用。只有一种 API 或采样条件时，移除等效的“全部”选项、隐藏并禁用该筛选，在趋势说明中显示条件。存在多组条件时，按条件组筛选本面板的六张图，另一面板保持各自的筛选。
