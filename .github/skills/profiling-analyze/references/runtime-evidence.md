# 运行证据与参数

## 运行脚本与关键参数表

- 报告开头先按[测试条件与配置说明表](test-conditions.md)组织 case 条件摘要，下列运行参数表作为详细来源。配置、用户确认的 batch 测算假设及实测分列；已有测算确认时继续使用，不要求先证明每个 step 的实际 batch。
- 以用户提供的本次启动脚本为配置依据。发现脚本与观测冲突时，列出参数、证据和影响；日志缺失本身不足以否定脚本配置。
- 只读解析实际启动命令、未注释的参数、环境变量及变量来源，不执行启动脚本。注释中的备选配置不能混入参数表；外部变量或条件分支无法确定时明确标注，不猜测值。
- 用户要求输出报告时，在该次 outputs/reports 目录生成中文 `run_parameters.md`，并从主报告链接。表格包含参数名、配置值、分析含义及脚本路径/行号，覆盖模型、框架声明、DP/TP/EP、异步调度、投机方法与候选数、图执行、调度容量、权重加载、关键优化开关和 profiler 选项。敏感字段脱敏。
- 配置与测量分列：并发/token 上限、候选数和图捕获尺寸属于配置；实际 batch、forward 次数、接受数和 Decode 次数需要观测。记录 rank 覆盖范围，并分别注明环境版本声明与源码提交。缺失测量项标为未知，继续展示可测耗时。
- 报告正文和表头使用中文，原始参数名、事件名及代码符号保持原文以便追溯。

## 阶段判定与证据分级

- 区分运行路径（如 decode_path）、host 函数、main/draft 设备 forward、层内 attention/MoE、算子签名这五层。每项声明都应指出是哪一层，不把 forward 数、候选 token 数、模型层数混为一谈。
- 用户确认运行版本后，记录源码与配置的哈希及关键符号。每次分析用 `steps --runtime-root ... --runtime-script ... --runtime-config ...` 生成 `runtime_evidence.json`，供本次产物共用；已确认的函数语义按该版本解释。
- 分别记录源码/配置契约、trace 直接观测、动态重建和未采集信息。execute→sample、DSpark 角色及 output record/synchronize 属于源码语义；graph replay generation、请求 ID 和采集完整性仍需运行时证据。
- `phase=decode_path` 需要配置与实际 replay 调用链符合已审查源码分支；它不证明请求级 token 阶段、实际接受数或 warmup 已排除。`role_verified=true` 只确认 main/DSpark 角色，成员质量与完整性另看 association/conflict/partial。
- 已支持契约只对对应源码哈希启用；新源码、配置变化或不符合观测时重新核验，不无条件升级，也不静默沿用旧版本结论。模型专属规则放在实现/配置与本次证据产物中，不塞进通用流程。

## 关联链

执行 `steps` 后，核对 `association_chains.csv`、`missing_evidence.csv` 和可选的 `runtime_evidence.json`。沿 Python parent IDs、queue flow、runtime connection、output record/synchronize 检查因果链；FIFO 另作窗口覆盖。复用 artifact 时重验规则与源码，并分别记录角色、执行路径、capture 完整性、时钟校准和 generation 身份的证据。

## 核验运行源码与模型结构

先按[调用者确认清单](test-conditions.md#模型与部署的调用者确认清单)确定本次模型/减层、实际投机方法、部署及并行通信配置。不要把本地存在 DSpark 源码或其默认值当作本次已启用 DSpark；新方法按实际实现建立契约。Host 父链缺失时使用[模型、算子与 Tracing 重建](model-trace-reconstruction.md)核验角色和设备边界，记录为结构重建证据。下述 runtime CLI 和 Python 链是现有自动适配范围，不是所有模型分析的必要条件；重建证据不得直接伪造现有 artifact 的验证状态。

在解释专属模块和阶段前，优先使用用户确认的本次运行源码、配置和脚本；没有本地运行版本时，再查询 Hugging Face 发布方仓库、官方开源实现与技术文档。不为每个模型维护独立提示 Markdown，也不在已提供运行源码时反复要求缺失日志证明其可信度。

恢复网络输入时，沿模型 forward 的实际分支识别参数，并核对输入准备、有效切片、padding、Cast 与 Embedding 的传递关系，再关联入口 kernel 的 Shape/Dtype/Format。源码参数名提供语义，执行事件与 CSV 提供本次观测；两者共同支持入口输入说明，不能只凭 Shape 相同确认张量身份。提取步骤、token 计数和记录字段见[模型入口张量与 Token 计数](data-sources.md#模型入口张量与-token-计数)。

1. 记录用户确认的运行源码根目录、实际脚本、模型配置，保存内容哈希与关键符号位置；行号差异本身不证明版本不匹配，具体逻辑冲突必须指出。只读解析，不执行部署脚本，不上传源码/trace。
2. 核对 worker 调度、execute 状态写入、sample 状态消费、模型/草稿 forward、图执行分支、异步输出队列及 record/synchronize 的契约。将源码规则与 trace 的 Python parent、flow、runtime connection、graph 成员及对象地址代次逐段匹配。
3. 分开记录四种证据：**源码/配置确认**（函数用途、条件分支、静态顺序）、**trace 直接观测**（事件时间、显式 flow）、**动态重建**（缺少直接身份时的受约束匹配）、**确实缺失**（未采集身份、时钟、请求计数）。不能把源码确认直接升级为所有设备事件显式归属，也不能因动态字段缺失否定已确认的函数语义。
4. `steps --runtime-root ... --runtime-script ... --runtime-config ...` 用已审查源码契约指纹生成 `runtime_evidence.json` 并附入 canonical artifact。只在源码匹配、配置条件满足、实际调用链匹配时提升阶段/角色语义；源码变化需重新审查，不能自动猜测。后续消费者加载时重验源码、配置及完整 trace。
5. 阶段须明确层级：运行阶段（prefill/decode执行路径）、host 函数阶段、main/draft 设备 forward、层内 attention/MoE 和算子签名不能混作一层。`decode_path` 表示配置与实际分支确认的 decode 执行路径，不证明每个请求的 token 阶段、接受数或 warmup 已排除。`role_verified` 仅确认模型角色，设备成员完整性另列。
6. 模型专属边界由对应源码、config 和算子标记共同校验；不按相似名称套用，不把时间交集等同调用因果。无适配实现或规则不匹配时保留未知/报错，并记录具体补采字段；公开资料只作为对应版本补充，不冒充部署图。


## 扩展链验收

规则 v2 使用 association_chains.csv / missing_evidence.csv：核对 runner state、runtime queue/connection、设备 MODEL_EXECUTE graph activation、Event 对象 epoch；动态 inferred 与直接 flow evidence_linked 分开计数。可选 runtime_evidence.json 确认规则源码语义，不改变这些成员置信度。Python parent id 必须按 pid/tid 唯一且边界一致，多个 execute 覆盖状态拒绝映射；Event 地址重录/复用必须按 epoch 检查。无显式 graph replay ID 不提升动态身份为 verified；禁止为了覆盖率按相邻时间或盲 FIFO 绑定 output。已提供运行源码时，不再重复泛称“版本未知”；明确缺的是哪些运行时 ID、capture 或时钟信息。报告保留具体完整性 blocker 与补埋点位置，不能把完整 observed chains 宣称为完整已验证 Decode 延迟。
