# 推理流程时间线模型

报告沿用[四章模板](../assets/report-template.md)：第二章“整体耗时总览”展示 Host / NPU 阶段汇总与趋势，第三章“Rank / Step 分析”的展开明细以 Host / NPU 时间线呈现所选真实 Step 的推理流程，不另设时间线主章节。下列阶段是独立统计类别，分别建立事件成员、边界和耗时；独立不表示必须串行、只出现一次或两侧一一对应。Free 明确表示 NPU 空闲，不表示内存或资源释放操作。

## Host 阶段

| 阶段 | 统计边界与内容 | 排除与区分 |
| --- | --- | --- |
| Tokenizer | 本次请求文本转 token IDs 的主机调用区间 | 不包含请求排队、模型执行；预分词输入未调用时为不适用，未采集则为未测量 |
| 输入准备 | 主机组织当前 batch 的 token、position、索引、KV/attention metadata 等输入的处理区间 | 与设备 Input Prepare 分开；嵌套的 runtime 下发调用从此类独占时间剥离 |
| 算子下发 | 主机提交 kernel、通信、拷贝或图执行任务的 runtime 调用区间 | 图 replay 按实际下发调用记录，不虚构逐 kernel 主机调用；整个 execute_model/forward 不是下发耗时 |
| 输出返回 | 本轮结果向 Host 回收、等待结果就绪及结果整理的主机处理区间，终点为 token 结果交给输出处理方 | 在明细区分等待与主机处理；不含 Detokenizer、下一轮准备或未采集的网络发送；不能以异步提交返回作为结果就绪 |
| Detokenizer | 输出 token IDs 转文本的主机处理区间；流式输出可重复发生 | 不包含输出等待或网络发送，不按模型 step 数复制请求级调用 |

Host 按进程/线程保留子轨。同一线程的嵌套阶段按已核验的最具体操作拆分，父区间减去已归类子区间后统计独占时间；原始包含子调用的区间留作明细。不同线程的真实并发保留，不强制互斥。调度、IPC、未识别的 CPU 工作等不能强塞进上述五类，作为覆盖缺口在明细中列出。

## NPU 阶段

模型阶段可以由已核验 Host 链或[源码、算子与设备结构重建](model-trace-reconstruction.md)支持；分析器尚未消费的重建结果单独注明，不改写已有 canonical 成员。先记录精确 forward 边界及独立 logits 边界，再按下表聚合为模型执行阶段；不要把模型执行的聚合范围误称源码 forward。Target/Draft 的结构与投机方法按调用者确认配置选择，不预设 DSpark 或固定层数。

| 阶段 | 统计边界与内容 | 排除与区分 |
| --- | --- | --- |
| Target 模型执行 | 主模型 forward 对应的设备计算与模型内部通信，包括已核验的 logits 投影 | 不包含独立输入准备与 Sampling/Verify；主模型为验证候选 token 计算 logits 的 forward 仍属于 Target |
| Draft 模型执行 | 草稿模型 forward 对应的设备计算与模型内部通信，多次 forward 保留为多个区间 | proposer 的整个调用不是纯 Draft 执行；其内部独立准备、采样操作分别归类 |
| Sampling/Verify | 设备采样、采样概率处理、候选接受/拒绝判定及已核验的结果选择操作 | 与 Target 的 logits 计算分开；使用该类记录目标或草稿采样，并保留角色标签；不能因函数名为 sample_tokens 就把其内 Draft 执行全部算入 |
| Input Prepare | 为后续模型执行准备输入的设备算子及 H2D 传输，如输入索引构造、布局整理和必要初始化 | 依据调用链和用途确认，不能把所有 gather/copy 都归入；D2H 输出拷贝不冒充输入准备 |
| Free | 所选设备、时钟与观测窗口内，没有设备任务执行的区间 | 是由设备活动区间补集计算的状态，不是某个 kernel 的 duration；不等于某一条 stream 空闲 |

同一设备事件只能归入一个活动类别。优先根据已核验的具体用途识别 Input Prepare、Sampling/Verify，再对剩余模型 forward 成员区分 Target/Draft；这不是按名称套用的固定匹配规则。融合事件不能可靠拆分时保留融合/未分解状态与原始时长，不按比例拆造独立阶段。共享、冲突、未知成员和输出拷贝等未覆盖活动保留审计分类，不能改算 Free。

阶段空白时，先检查 `operator_details.csv` 的 Host Self/Total、`api_statistic.csv` 的下发 API 汇总和 `step_trace_time.csv` 的 Free，按[数据来源与入口输入](data-sources.md)核验关联与范围。全采集算子/API 汇总、导出器 Free 可以独立展示；缺少 canonical step 映射时不能直接填入本节逐 step 阶段表。已有数据未接入或匹配器漏掉实际图执行 API，应明确为解析缺口，不自动归因于采集缺失或要求新增打点。

新阶段分类是已有 canonical 成员上的展示与统计视图，不改写 step、forward 归属或现有 MODEL/main/draft 指标。页面 Target 对应现有 main 角色；旧指标包含哪些成员继续按原定义展示，不能把旧包络耗时直接当成新阶段的独占活动时间。

## 执行关系与观察范围

请求级流程为：Tokenizer 产生输入 token，经一轮或多轮模型处理得到输出 token，交由 Detokenizer 产生文本。每轮 Host 准备输入并下发任务，NPU 执行相应设备阶段，Host 回收结果。Input Prepare、Target、Sampling/Verify、Draft 的具体先后和重复次数由本次运行版本及 trace 决定，不按阶段清单的排列顺序拼接。

先只读核验本次运行源码的 `_prepare_inputs`、`execute_model`、`sample_tokens`、proposer、sampler/rejection sampler、异步结果回收以及 tokenizer/detokenizer 路径，再用 parent/flow/runtime/graph 证据关联设备事件。函数是定位入口，不是按名称即可认定的阶段边界。沿用[运行证据](runtime-evidence.md)的版本与完整性要求。

每条时间线标注 request（若已采集）、canonical step、DP rank、device、时间窗口和时钟。请求级 Tokenizer/Detokenizer 不均摊到各 step；只采到 Decode 局部窗口时，展示该窗口并标明未覆盖的请求级阶段，不补造完整请求时间线。

两侧有校准证据时共用时间原点，并按实际时间位置展示重叠与依赖；未校准时分别使用本侧时间轴，标“未校准”，不计算跨侧等待。父子链和 flow 支持的依赖才能画箭头。跨轮重叠、流式输出、多个 stream 的并发保留为子轨，不压成串行堆叠条。

多 rank 默认逐 rank/device 展示或选择查看，不把多卡事件拼成一张虚构设备时间线。概览不能把跨 step 平均时长顺序拼接成实测流程；汇总数值可单列，时间线展示明确选中的实际 step/连续窗口。只有提供选择规则与实际 step ID 时才可用代表性样本，不称其为平均执行流程。

## 耗时与 Free 的计算

阶段主值使用该阶段事件区间的并集时长，命名“阶段活动时间”；每段原始起止位置保留。首次开始至末次结束的长度另称“阶段执行跨度”，kernel 时长之和另称“算子累计执行时间”，都不能互相替代。多次重复阶段之间的空隙不涂成该阶段活动。

设 W 为明确标注的设备观测窗口，A 为同一设备时钟下、所有已观测 stream 的有效设备任务区间并集，则：

- Free 区间 = W 减去 A；Free 时间 = W 的时长减去 A 在 W 内的并集时长。
- A 包含计算、通信、传输及其他有效设备任务，也包含未归类或归属相邻 step 的活动；仅筛选 Target/Draft 的事件不能用于计算整卡 Free。主机 API、宽泛父级 span 和计数器采样区间不作为设备执行任务。
- 仅为窗口统计裁剪区间，不改变原始事件或 canonical 成员。W 的边界必须来自采集窗口或已核验的设备/跨侧边界；不能用未校准 CPU 时间裁剪 NPU。
- Free 与任何有效设备活动不相交。不同活动阶段的事件虽然不重复归类，其时间区间仍可能并发；设备活动并集 + Free = 窗口长度，但各阶段活动时间之和 + Free 不一定等于窗口长度。
- 未覆盖的 stream、设备任务类型或采集缺失可能把活动误判为空闲。完成任务覆盖核验后才能标“Free（NPU 空闲，按 trace 任务口径）”；证据不足时 Free 标“未测量”，候选空隙在明细注明“未观测到设备任务”，不声称硬件整体空闲或实测利用率。
- main/draft 内部间隙、main→draft 阶段间分离继续使用原指标定义，不替代 Free。Free 也不直接归因为 Host 慢、通信等待或可消除开销，归因需要额外依赖证据。
- `step_trace_time.csv` 的 Free 保留导出器原口径，与上述逐 step Free 分列；只有窗口、任务分类、覆盖及 step 映射核实一致后才比较数值。Step 为空的单行汇总不得按轮数均摊，详见[导出器 Free 与逐 Step Free](data-sources.md#导出器-free-与逐-step-free)。

## 展示与验收

主视图固定 Host 五类与 NPU 五类图例，阶段名称和耗时就近展示，Free 使用浅色；同类跨侧阶段仍标明 Host/NPU。详情包含成员事件 ID、实际起止、rank/step/device、来源与状态；细小区间可缩放或悬浮查看，不能放大伪造时长。

缺失阶段显示“未测量”及具体缺口；已核验不发生的阶段为 0 或不适用。未分类活动用中性覆盖标记及明细呈现，不作为额外业务阶段，不冒充 Free。Host 五类不保证覆盖全部请求耗时；NPU 未分类非空时明确覆盖范围。

验收核对：阶段成员无重复分配，嵌套主机区间无重复计时，时钟与观察窗口清晰，Free 补集与全部设备活动守恒，未归类活动不进入 Free，原 canonical 成员未变，局部采集不补造 Tokenizer/Detokenizer，多卡与多轮汇总不伪造串行时间线。仅修改技能规范不等于渲染器已经支持这些阶段；实现与真实 trace 验证结果另行记录。
