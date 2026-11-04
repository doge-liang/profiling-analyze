# 可视化与负载统计

## 统一 step 可视化与负载统计

- 总览按[推理流程时间线模型](inference-timeline.md)组织 Host/NPU 两侧独立阶段。该视图在现有 canonical 成员上分类，不把 execute/sample 等宽泛父区间直接作为独占阶段，不用模型内部间隙代替 NPU Free。
- `timeline` 导出本地离线中文 HTML 泳道和 Trace Event JSON。按实际 host 进程/线程、设备流展示已观测事件与模型设备执行区间，使用 canonical step ID 关联；可用重复的 `--step` 选择轮次。HTML 显示过滤不重新定义轮次。
- 只展示有证据的 execute、输入准备、metadata、main、draft、采样、输出等阶段及其 duration；缺失的 Tokenizer、Scheduler、DeTokenizer 不补画为已采集阶段。区分原始事件、合成执行区间和推定关联，不按示意图强行补齐事件或顺序。
- 保留原始事件 ID、绝对 ns、明确的相对原点及时间单位。JSON 使用 Trace Event 的微秒 ts/dur，先在整数 ns 中减原点再转换，避免绝对大时间戳精度损失。供 MindStudio 导入的 Trace JSON 使用 ASCII 字节且 **JSON 解析后的所有字符串也保持 ASCII**：新增泳道/阶段标签及提示用英文，原始非 ASCII 文本以可逆的字面反斜杠转义展示；中文原文仍在 HTML/CSV 和关联产物中。MindStudio Insight 8.3.0 已实测会在内部转换解码后的中文，单独 `ensure_ascii=True` 不足以避免乱码，甚至可能破坏 Slice Detail 响应 JSON。不要盲目转 GBK、修改原始采集或将静态 JSON 解析通过当作查看器详情验证。区分真实解析服务的导入/详情接口验证与 GUI 验证，分别记录版本、结果及未验证项。
- 计算 host/device 跨侧等待前，先核验时钟校准；图上的位置与连线只用于展示。分别标注 main/draft/MODEL 设备侧执行耗时、设备活动时间、主机 execute→output 耗时和全部关联设备侧执行耗时。整轮时延按起止边界计算。
- 通信优先读取 canonical step 的归属汇总；legacy FIFO 报告仍是窗口覆盖，不用于替代逐 step 归属。设备通信并集/重叠的分母明确为所统计设备范围，host Gloo 单列，不混合跨时钟分区。
- 按 canonical step 和 main/draft 范围去重统计算子，展示签名与 Top20。占比的分母是该范围纳入的算子累计执行时间；仅覆盖已映射阶段时注明子集范围。未知、共享和冲突归属另列。
- 验收各产物的 trace digest、rank 命名空间与 canonical IDs 一致；按事件成员核对阶段边界、区间并集和占比分母。提供图、CSV、JSON 链接及复现命令，明确筛选范围、缺失信息和推定质量。用户已排除的不相关运行日志不得作为配置、阶段或性能证据。
