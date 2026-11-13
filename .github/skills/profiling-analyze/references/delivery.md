# 交付与清理

## 正式报告的分享包导出

正式报告完成数据与页面核验后，逐份使用 `export` 导出分享 ZIP，作为报告交付的最后一步；每份报告一个包，直接打开该报告的命名 HTML，不生成统一入口。用户只要本地目录或明确不要压缩包时遵从其要求。仅导出已有报告不重新收集测试条件、不重算 trace，也不上传或代发给收件人。

在分析器根目录运行，输入、输出都用切换目录前解析的绝对路径：

```powershell
python -m profiling_analyze export --input D:/work/outputs/reports/case-a --output D:/work/outputs/deliverables/Model_decode_BS4_Ascend-950DT_profiling_20261101_183117.zip
python -m profiling_analyze export --input D:/work/outputs/reports/case-b --output D:/work/outputs/deliverables/Model_decode_BS8_Ascend-950DT_profiling_20261101_191034.zip
```

- 每次 `--input` 接受一个报告目录或显式 HTML，多份报告分别调用。目录优先采用 `report_presentation.json` 的命名入口，再兼容 `workload_report.html`。包内顶层直接放命名 HTML、`assets/`、`data/` 和附件，保持相对层级，不额外套同名长目录；每包解压到独立文件夹。
- `--output` 使用命名 HTML 的同名 `.zip`（可读取 `report_presentation.json.zip_filename`），必须位于所有输入目录外。用户未指定时放在调用 Skill 前的工作目录 `outputs/deliverables/`；已有包不覆盖。
- 默认 `--mode share` 打包入口 HTML、`assets/`、`data/`、已链接的本地依赖和核验附件。未链接的原始事件 CSV、`report_data.json` 默认不打包；被页面直接链接的大文件仍会纳入，不能为减小体积制造失效链接。
- 用户需要完整报告归档时用 `--mode full`，包含所选报告目录全部文件；不自动搜集目录外的原始 profiling 或运行源码。
- 两种模式均附打开说明和逐文件 SHA256 清单，说明中写明直接打开的报告文件名；检查本地 HTML/CSS 引用、动态 Rank 数据、来源文件状态、ZIP CRC 和归档内容哈希。缺文件、运行时依赖远程资源、链接越出报告目录或输出重名时报错，不将不完整包作为完成产物交付。旧模板若链接外部审计目录，先使用完整的原报告入口，或将必要资料整理到独立交付目录并修正链接后再导出。
- 成功时同时写入 `<包名>.validation.json`，返回 ZIP 路径、大小、报告数、文件数和校验结果。导出器不重新做浏览器或原始数据数值验收；原报告已有验证记录作为附件保留。

交付包生成后，在新的独立目录完整解压，按接收者视角直接打开命名 HTML，检查标题、Rank 数据加载、Step 筛选、Target/Draft 切换和离线依赖。浏览器必须只访问解压目录内的资源；检查不能依赖原报告目录。CLI 本身不启动浏览器，Agent 使用宿主可用工具验收并保存记录；工具受限时明确记录未完成项，不把 CRC 校验称为浏览器验收。

交付回复逐份提供 ZIP 链接和大小，说明“先完整解压，再用 Edge / Chrome 直接打开对应的报告 HTML，不要在压缩包内直接打开或单独移动 HTML”。只交付一个 HTML 链接不足以完成多文件报告的分享任务。

## 最终产物与清理

- 结果交付到用户指定位置，或调用 Skill 前的用户工作目录下 `outputs/reports/` 中的新目录。报告、缓存、生成的配置和分析中间产物不因切换执行目录而默认写入 Skill 安装目录或分析器源码目录；现有历史结果不自动移动或删除。
- 单组 HTML 与 ZIP 使用源 profiling 压缩包的同一主体，例如 `10t_e224_dp16_ep16_bs4_s7_api1_decode_1101.html/.zip`。优先取 `case.profiling_archive` / `case.source_archive`，或已按源包命名的 `case.name`，移除 `.tar.gz` 等压缩扩展名；原名正常时保持完整。`s7` 等步长信息保留，分析参数取已核验配置。超长时缩短前缀并保留参数标签、短哈希，使含扩展名不超过64字符；完整源包名继续保存在配置中。缺少源包名时使用配置命名并纳入 S。ZIP 文件名可直接使用源主体，导出器保留命名 HTML。网页标题仍展示完整测试信息，时间使用采集证据。检查完整解压路径并保持较浅层级。`workload_report.html` 可作兼容入口。仅改名复用已验证数据。
- 多文件离线报告至少连同同目录 `assets/`、`data/` 一起交付并保持相对路径；需附审计与复现资料时交付完整目录。发送压缩包时说明先完整解压再打开命名 HTML，不能只发送 HTML 文件。
- 设备结构与工作负载正式报告使用[四章模板](../assets/report-template.md)：部署与测试条件、整体耗时总览、Rank / Step 分析、模型层与算子分析。观测、瓶颈候选与验证建议属于总览，统计口径、数据质量、复现与验收记录放在总览展开明细，不追加第五章及后续主章节。减层外推专题按[外推工作流](ep-extrapolation.md)的交互布局交付。
- 交付中文参数表、阶段判定依据、逐 step 边界与耗时、HTML/JSON、通信及算子统计。阶段判定列明源码符号、配置条件、trace 证据和剩余缺口；附本次验证结果及从原始输入执行的复现命令。
- Windows 下写入中文确认说明时，优先执行保存为 UTF-8 的脚本文件；不要把含中文的脚本经默认编码的 PowerShell 管道传给 Python。仅设置 Python 的 UTF-8 模式不能恢复管道已替换成 `?` 的字符。交付前同时核对 JSON 中的说明和浏览器实际显示，检查连续问号、替换字符及关键中文原文；语法通过不等于文字正确。
- 临时探索脚本、截图、解析器探针、重复 smoke 和被最终版本替代的输出，在用户授权范围内于验证完成后清理。删除前核对依赖、最新报告链接和复现入口；保留简明清理清单。原始 profiling、运行源码配置、正式分析器、测试与最终必要证据不能当作中间文件删除，来源不明的历史结果不动。
