# 分析工作流

## 输入信息

按 SKILL.md 选择输入入口。正式报告先执行“读取文件 → 列出已知配置 → 集中询问缺项 → 生成报告”，相关配置缺失先收集答复；单项分析只询问当前命令需要的输入。文件和用户说明均无法提供、且用户已明确允许保留的缺项标为未知。

| 信息 | 示例或说明 |
| --- | --- |
| 分析目标 | 定位延迟、吞吐、计算、通信或内存问题 |
| 数据来源 | profiler 名称、版本、采集选项、导出格式 |
| 模型配置 | 模型类型、精度、batch size、序列长度 |
| 执行环境 | 框架版本、设备型号、设备数量、并行策略 |
| 运行阶段 | 训练、推理 prefill、decode、warmup 或稳态 |
| 分析范围 | step、rank、device、时间窗口 |
| 时间语义 | 时间戳单位、duration 单位、跨设备时钟是否对齐 |
| 对照基线 | 是否有相同条件下采集的基线数据 |

## 输入目录与字段校验

新分析从原始导出目录开始。`top` 和报告刷新所需的已有产物见 SKILL.md 输入表。按所选命令检查下列文件：

```text
ASCEND_PROFILER_OUTPUT/       # --profile：一次采集的一个 rank
  trace_view.json            # 所有 trace 命令必需
  kernel_details.csv         # stages / copies / report 必需
  operator_details.csv       # 可选：Host 算子 Self / Total 耗时
  api_statistic.csv          # 可选：API 次数与耗时汇总
  step_trace_time.csv        # 可选：导出器计算、通信与 Free 统计
```

- `trace_view.json`：UTF-8（可带 BOM），非空事件数组或含非空 `traceEvents` 数组的对象。`X` 事件需 `name`、`ts`、`dur`、`pid`、`tid`；`s/t/f` 需 `name`、`ts`、`pid`、`tid`，`async_npu` flow 还需 `id` 或 `id2`。`ts/dur` 为微秒有限数值，duration 非负，`args` 若存在必须是对象。能解析 Trace Event 外壳不代表适配其他 profiler；归属还依赖已支持的 Ascend 事件名、设备 args、flow/graph 字段，缺链如实保留。
- `kernel_details.csv`：UTF-8（可带 BOM），必需列为 `Name`、`Stream ID`、`Task ID`、`Start Time(us)`、`Duration(us)`，时间单位微秒。应与该目录 trace 对应同一次采集、同一 rank；缺 shape/dtype/性能计数器不等于无耗时，只限制对应推断与估算。
- 相关指标存在空白时，先按[数据来源与入口输入](data-sources.md)检查六类输入输出签名字段及后三类补充 CSV 的实际值、粒度和关联字段。记录“未采集”“已采集但未接入”“关联未确认”或“范围不匹配”；补充文件不是所有命令的必需输入，盘点范围与 CLI 接入状态分别核验。
- `stages --config`：JSON 中 `num_hidden_layers` 为正整数，`compress_ratios` 为覆盖主模型各层的显式列表，128/4/0 分别对应 HCA/CSA/SWA；不把主模型配置套给 draft。字段通过仍需现有模型规则与 trace 标记匹配，不能只凑出配置使分析通过。
- `top --input`：先从原始 trace、kernel CSV 和模型 config 执行 `stages`，再使用本次 stages 输出，不把任意同名 CSV 当作已验证阶段结果；仅阶段排名可在缺少 canonical artifact 时执行，逐 step 结果须注明 unavailable。

## 异步调度下的轮次识别与事件归属

- 先判断 Host 上层调用、底层 Runtime 关联和设备结构各自的可用性。Host 调用链不足时，按[模型、算子与 Tracing 重建](model-trace-reconstruction.md)及调用者确认的模型/并行/通信配置恢复设备候选；下文 CPU candidate、canonical Step 与 v2 链描述现有 CLI，不代表模型结构重建必须依赖 Python 父链。
- 分别识别 CPU 调度轮次和 NPU 执行轮次，保存各自的边界、编号及依据，再通过证据关联。各统计模块共用本次核验的归属；CPU 与 NPU 保留各自的时间边界。
- 异步提交后，设备工作可能在 execute 返回后继续，也可能与后续 CPU 调度重叠。CPU 的 execute、队列提交、完成通知、get_output 仅作关联辅助，不能用其时间区间裁剪设备事件或直接定义 NPU 轮次。是否存在通知、通知代表何种完成状态以及 get_output 是否等待设备，必须核对实际框架与 trace，不预设固定的通知顺序。
- 优先核验显式任务/step 关联标识、CPU/NPU flow、graph replay 成员关系及依赖链，确认标识的作用域和复用方式。CPU 调用及其 flow 可以证明设备任务由谁提交，但 CPU 调用的时间边界不能替代设备执行边界。一个 replay 或 forward 也不自动等于一个 Decode；main/MTP 的角色与轮次关系需另行验证，不能仅按交替顺序配对。
- NPU 观测边界取已归属设备事件的最早开始和最晚结束，区间长度记为设备侧执行耗时；设备活动时间另按事件并集计算。归属不完整时标为部分观测，完整轮次结束仍待确认。阶段缺证据时保留 `unknown`。
- 将关联质量区分为证据确认、FIFO 等规则推定、未知或冲突；按时间相交只能统计窗口覆盖，不能证明因果归属。当前 communication 的 execute 开始至 FIFO 配对 get_output 返回窗口属于主机锚定的推定覆盖窗口，不是 NPU 轮次；不得将其 round_id 直接等同于 stages 的 forward_id。当前统一关联由 attribution.py 产生，使用 step_attribution.json 的 canonical CPU/device IDs；graph sequence 推定不能冒充显式 CPU 因果链。
- summary 分别列出 CPU/NPU 轮次标识与映射依据、execute 开始/返回、已关联设备开始/结束、output 返回，并注明各自耗时的起点。只有关联与 CPU/NPU 时钟可比性均验证后，才计算跨侧时差或从 execute 开始到设备结束的时延。main 与 MTP 分开列出 forward 次数、设备侧执行耗时、设备活动时间（事件区间并集）和算子累计执行时间，不混加为整轮延迟；无法测量的字段留空并说明原因。
- 跨轮事件、共享事件及关联冲突单列为纠偏记录：保留事件标识、时间、rank/stream、当前归属、相交轮次、跨越的边界类型、关联依据和待验证原因。跨过 CPU 返回边界可能只是正常异步，不能据此改挂下一轮；唯一归属负载按完整事件统计，窗口覆盖按交集统计，未知或共享事件不强行分配或均摊。
- 先识别 rank 内轮次，再验证主模型/draft 的 DP AllReduce 同步对，按可比较主机时钟中的共同正重叠、相互唯一和执行顺序跨 rank 对齐；共同标识和用户确认映射仍兼容。局部序号或结束时间接近本身不足以确认对应关系。同步不用于裁剪 NPU 事件；标出截断、缺失和歧义，并在完整轮次延迟汇总中列明排除数量与原因。

## 证据与统计约定

### 统一时间术语

文档、脚本生成的标签及报告使用以下术语；现有 `span_ns`、`busy_ns`、`duration_ns` 等字段名保留，按其统计范围解释，不改动数据接口。

| 术语 | 定义与使用场景 |
| --- | --- |
| 设备执行区间 | 同一设备时钟域、当前统计范围内，已关联设备事件最早开始到最晚结束的时间区间；用于描述起止边界、绘图和区间并集运算 |
| 设备侧执行耗时 | 上述区间的长度，即最晚结束时间减最早开始时间；包含区间内空闲间隔。用模型／主模型／草稿模型或 MODEL／main／draft 指明范围 |
| 设备活动时间 | 已关联设备事件区间并集的总时长；重叠部分只计一次，不代表整卡利用率 |
| 算子累计执行时间 | 纳入范围内去重后的各算子执行时间之和；并发算子的时间分别累加，可超过设备侧执行耗时 |
| 主机侧执行耗时 | 明确标出主机起止事件，例如 execute 开始至关联 output 返回；与设备侧指标分列 |

关联不完整时标注“仅覆盖已关联设备事件”，不能称为完整一轮耗时。MODEL 的设备执行区间覆盖 main 与 draft 成员；其设备侧执行耗时不是二者耗时简单相加。多轮相加时写“设备侧执行耗时之和”，取平均时写“平均设备侧执行耗时”；对区间求并集时写“设备执行区间并集的总时长”。

- 分列墙钟时间、累计事件耗时、自耗时和设备活动时间。端到端延迟按起止边界计算，并发与嵌套耗时保留在各自的累计指标中。
- 计算与通信可能重叠。判断可消除的等待，需要检查依赖链及其所在的关键路径。
- 明确 warmup、数据加载、同步等阶段是否纳入统计。
- 跨 rank 比较前确认采集窗口与 step 对应关系；时间轴分析需确认时钟对齐。
- 记录缺失字段、丢失事件、采样限制，避免将“未采集到”解释为“未发生”。
- 每项结论注明来源文件、事件类别或筛选条件，以及计算方法。

## 工作负载报告的统一范围

生成参考风格的 Decode 总报告使用正式 `report` 命令，完整规则见[工作负载报告契约](./workload-report.md)。这一入口读取完整 kernel CSV 并绑定 canonical 设备事件，不依赖层内 stages 子集覆盖。默认概览的汇总指标和聚合图表排除同一个首轮，其明细仍可按 Step 选择查看；Step 0 不添加“首轮”标签或特殊点形。main/DSpark/MODEL 切换同步改变事件集、估算覆盖和分母。不要将既有 ALL_UNIQUE_STEPS 全采集统计直接贴进排除首轮的概览。

实际指标和估算分开；硬件型号已知时先主动查询官方规格并匹配本次档位。DV2001.8G 仅在已有明确适用确认时作为假设，不用它自动填补缺项。无法核验的计数器跨核语义、有效分组长度、dtype峰值、实际输出token均保留缺口。首版结论只写直接观测与对比，不自动添加异常榜或优化假设。最终页面、CSV和证据统一验收。

## 已实现分析的选择与验收

- steps：先建立 rank-local CPU candidates 和独立设备 forward candidates；检查 event_associations 全设备覆盖与 association_issues 的缺链/复用/共享/冲突/跨边界记录。各 CLI 可通过 --associations 共用本次从原始 trace 新建的完整 artifact，加载时校验 trace 与规则；output 优先检查 pid-scoped Event record/synchronize epoch 和 Python 父链；通过时以 inferred 写入 step，失败留在 missing_evidence，不按 FIFO 填入。默认 phase unknown、完整性 partial；提供用户确认运行源码并通过审查指纹/配置/实际分支校验后，可以确认 decode_path 和模型角色。graph_sequence_inferred 等成员归组标签仍保留，不将角色确认等同全部事件显式归属或完整延迟。

- timeline：消费同一 association artifact，导出离线 HTML 泳道与 Trace Event JSON；按 host 线程、设备流及 forward 展示真实时间和可审计关联。检查原始事件 ID、canonical step ID、每个执行区间的起止边界、缺失阶段及筛选范围。合成执行区间不是新的设备工作量，不能与明细重复计时；main/draft/MODEL 与全部关联设备侧执行耗时分开。绝对 ns 保留于参数，JSON ts/dur 为减去已声明原点后的微秒；同屏 host/device 不证明时钟对齐。未实际 GUI 导入时只声明格式验证，不承诺所有 MindStudio 版本支持。
- stages：先确认当前分析器支持目标模型及其阶段划分规则，再提供单 rank 导出目录和所需 config；事件归属及适用的模型专属校验通过后分析阶段。检查 analysis_metadata.json 的覆盖数与 unassigned_operators.csv，不能丢弃未归属事件。
- top：读取本次 stages 输出及同一 association；保留既有 forward/stage 排名，并按 canonical step 分组。只汇总 forward_member，每 scope 按 kernel_id/source event 去重；从 association 核验归属，不能直接信任任意 CSV step 列。逐 step 占比分母是已纳入的唯一阶段算子累计执行时间，不是该 step 所有设备事件或墙钟时间；报告未映射、冲突、共享与数据子集范围。跨阶段完整时长不可相加当延迟，全部签名见 operator_signature_summary.csv。
- copies：检查 preparation_copy_details.csv 的 chain_status、device_link_status、cross_clock_status；缺失或异常延迟必须保留空值，不能当 0。
- communication：通信事件匹配规则默认使用 ascend_default；自定义时通过 --communication-config 传入已核实的 JSON v1 配置，用于匹配事件、确定类别及统计纳入范围。按根 README 契约，用 load_config(path).match(event) 预览实际本地事件的 category、规则 id、source、排除原因；不要为提高覆盖率擅加未经证实的规则。用户规则首命中优先、未禁用内置其次、compute fallback 最后；排除类别保留分类，不能改为 compute。这是规则通用化，不是通用 profiler，schema/FIFO 假设未放宽。
- communication 逐 step 验收：按 canonical step 的唯一设备事件归属统计，不在 CPU execute/output 窗口裁剪设备任务；确认所属 step、设备范围、通信事件匹配规则配置 hash 和占比分母。未知/冲突/共享明细单列，host Gloo 与设备统计分开；缺失 output 或 FIFO 失败不能阻止设备归属统计。并集、重叠和累计耗时分开，排除类别保留原分类。
- communication legacy FIFO 验收：检查 FIFO 数量、顺序、线程约束；四互斥分区和窗口并集应守恒。核对 details included_in_related 与 HTML 动态范围，metadata effective_config/config_hash/rule_hit_counts 和未分类摘要；命中/未知计数在全 trace 正时长 X 事件去重前统计，摘要只保留前 100 个 256 字符名称前缀，不是 Top-N。融合与 host 等待不代表网络利用率。
- 多 rank 通信汇总先检查 config_hash 一致，再验证时间窗口和时钟。通信命令仍按单 rank 输出；报告总览的多 rank 统计使用显式 step 映射入口，见工作负荷报告契约。不修改历史 outputs 脚本，也不能把 hash 相等视为跨卡对齐证明。
- 时间输入/CSV 输出为微秒，区间运算为整数纳秒，HTML 使用 ms/%；不自动排除 warmup 或校正时钟。
- 维护分析器或执行回归评测时，在仓库根目录执行 `python -m unittest discover -s tests -v`；普通分析按所选命令验收产物，不额外运行全套测试。真实 smoke 从选定 rank 的原始 trace 开始；阶段排名先重新生成 stages，阶段/通信验证由分析器读取完整 trace。先评估内存，不向对话或外部服务传输。

实现与完整字段说明见根 README；用户指定的输出路径优先，否则使用调用 Skill 前的用户工作目录下 `outputs/reports/` 中的新目录。切换到分析器目录前解析为绝对路径；输出与缓存遵循 [Skill 路径规则](../SKILL.md#定位与执行)，不覆盖输入。

