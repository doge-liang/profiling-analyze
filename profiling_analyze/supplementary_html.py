"""Display export-scope evidence independently of canonical-step filters."""
from .capture_sources_html import CAPTURE_HTML, CAPTURE_JS

SUPPLEMENTARY_HTML = r'''<details id="supplementary-panel" class="report-details">
<summary>补充数据：Host 算子、API 与导出器 Free（原导出范围）</summary>
<p class="note">此处保留各 CSV 的原始统计范围，独立于上方 Step 筛选。不会按有效 Step 数均摊，也不会把导出器 Free 直接填入逐 Step NPU Free。</p>
<label>数据 Rank <select id="supplementary-rank"></select></label><div id="supplementary-sources"></div>
<h3>设备采集元数据</h3><div id="supplementary-device-metadata"></div>
<h3>设备任务覆盖核验</h3><div id="supplementary-task-coverage"></div>
<h3>指标状态与补齐条件</h3><div id="supplementary-missing-data"></div>
__CAPTURE_SOURCES__
<h3>Kernel 签名覆盖</h3><div id="supplementary-signatures"></div>
<h3>Attention 消费的 KV 存储张量</h3><div id="supplementary-kv"></div>
<h3>Host 算子耗时</h3><p class="note">Self 排除内部子算子；Total 包含子调用。各项为原导出范围累计值，跨线程累计不是墙钟时延。</p><div id="supplementary-host"></div>
<h3>Host API 汇总</h3><p class="note">Time 已是累计耗时。不同层级的 API 可能嵌套，表中不相加为下发总时间；同步等待、拷贝与下发分别标注。</p><div id="supplementary-api"></div>
<h3>下发 API 与 Trace 对照</h3><div id="supplementary-reconciliation"></div>
<h3>导出器 Free</h3><p class="note">Free 为导出器计算/通信分类下的剩余时间。Step 为空时只表示未提供 Step 标识的汇总；不代表当前共同有效 Step 的硬件空闲，Communication=0 也不能排除融合通信。</p><div id="supplementary-free"></div>
<div id="supplementary-downloads"></div></details>'''.replace('__CAPTURE_SOURCES__', CAPTURE_HTML)

SUPPLEMENTARY_JS = CAPTURE_JS + r'''
function supplementaryReports(){return array(D.supplementary_reports).length?D.supplementary_reports:D.supplementary?[D.supplementary]:[];}
function supplementaryFor(rank){const reports=supplementaryReports();return reports.find(r=>String(r.rank_id)===String(rank))||(reports.length===1?reports[0]:{});}
function supplementaryStatus(s){return ({available:'已接入',partial:'部分记录有效',empty:'空文件',not_collected:'未采集',invalid:'文件无效或设备冲突',unsupported_schema:'表头不支持'})[s]||s||'未提供';}
function supplementaryUs(x){return numeric(x)===null?'未提供':ms(Number(x)*1000);}
function supplementaryGapStatus(s){return ({available:'已接入',partial:'已接入部分观测',association_unconfirmed:'关联待确认',coverage_unconfirmed:'覆盖待核验',scope_not_covered:'范围未覆盖',runtime_values_missing:'运行值缺失',semantics_unconfirmed:'聚合语义待确认',counter_missing:'所需计数器缺失',historical_snapshot:'保留旧快照'})[s]||s;}
function supplementaryScopedFree(rank,detail){
 const coverage=obj(supplementaryFor(rank).device_coverage),sample=array(coverage.samples).find(s=>s.step_id===detail.step_id);
 if(!coverage.coverage_verified||!sample||sample.duration_ns==null||sample.clock_id!==detail.clock_id||detail.start_ns==null||detail.end_ns==null)return null;
 const a=BigInt(detail.start_ns),b=BigInt(detail.end_ns);if(a<BigInt(sample.window_start_ns)||b>BigInt(sample.window_end_ns)||b<a)return null;
 let total=0n;for(const interval of array(sample.intervals)){const x=BigInt(interval.start_ns),y=BigInt(interval.end_ns),left=x>a?x:a,right=y<b?y:b;if(right>left)total+=right-left;}
 return Number(total);
}
function supplementaryPhaseDetails(r,selected){
 const bundle=supplementaryFor(r.rank_id),ids=new Set(selected.map(s=>s.step_id)),samples=array(bundle.phase_samples).filter(s=>ids.has(s.step_id)),root=reset('phase-evidence');
 if(!samples.length){empty(root,'当前范围没有新增阶段记录。');return;}
 note(root,'下表按当前 Rank / Step 选择。Host 输入准备为已识别调用的线程内并集并扣除提交 API；输出返回包含等待。NPU 活动时间取成员并集，Free 窗口包含模型外任务。');
 table(root,['Step','侧 / 阶段','活动耗时','等待','处理','口径 / 状态'],samples.map(s=>[s.step_id,s.side+' / '+(stageDefinition(s.side,s.stage)?.[1]||s.stage),structureTime(s.duration_ns),s.wait_ns==null?'—':ms(s.wait_ns),s.processing_ns==null?'—':ms(s.processing_ns),s.reason]));
 details(root,'阶段成员、来源和实际区间',samples);
 const gaps=array(obj(bundle.device_coverage).samples).filter(s=>ids.has(s.step_id));
 table(root,['Step','设备窗口长度','全部导出活动并集','候选间隙','Free 覆盖核验'],gaps.map(s=>[s.step_id,ms(s.window_ns),ms(s.active_union_ns),ms(s.candidate_gap_ns),s.duration_ns==null?'未通过；不计入 Free':'通过（已导出任务口径）']));
}
function supplementaryInputSummary(){const reports=supplementaryReports(),rows=reports.flatMap(r=>array(r.entry_inputs));if(!rows.length)return '未确认；入口源码契约或执行链未满足，详见入口明细';const groups=[...new Set(rows.map(r=>`${r.role==='main'?'Target':'Draft'} ${r.parameter} [${array(r.shape).join(',')}] / ${r.dtype} / ${r.format}`))];return groups.join('；')+'。按 Rank / Step 查看执行位置数、有效数与来源。';}
function supplementaryKVSummary(){const rows=supplementaryReports().flatMap(r=>array(obj(r.kv_tensors).rows));return rows.length?[...new Set(rows.map(r=>r.parameter+'：'+r.dtype))].join('；'):'未确认';}
function supplementaryEntries(r,selected,scope){
 const bundle=supplementaryFor(r.rank_id),ids=new Set(selected.map(s=>s.step_id)),rows=array(bundle.entry_inputs).filter(x=>ids.has(x.step_id)&&(scope==='model'||x.role===scope)),root=reset('model-entry-inputs');reset('model-entry-evidence');
 note(root,'执行 token 位置数来自入口张量 Shape，可包含 padding 或投机候选；有效输入数、padding 数、请求上下文和输出 token 数分别核验。参数身份由已核验源码与入口执行链重建，未取得张量地址。');
 if(!rows.length){empty(root,'当前范围没有通过核验的入口张量。'+(obj(bundle.entry_contract).reason||''));if(array(bundle.entry_issues).length)details(root,'未确认原因',bundle.entry_issues);return;}
 table(root,['Step / Forward','模型 / 参数','Shape / Dtype / Format','执行 token 位置数','有效 token 数','Padding 数','来源'],rows.map(x=>{const b=create('button','查看','operator-button');b.addEventListener('click',()=>{const panel=reset('model-entry-evidence');pre(panel,x);});return [x.step_id+' / '+x.forward_id,(x.role==='main'?'Target':'Draft')+' / '+x.parameter,'['+array(x.shape).join(',')+'] / '+x.dtype+' / '+x.format,x.execution_token_positions,x.effective_tokens??'未确认',x.padding_tokens??'未确认',b];}));
 if(array(bundle.entry_issues).length)details(root,'其他入口缺口',bundle.entry_issues);
 reset('model-entry-evidence');
}
function renderSupplementary(){
 const bundle=supplementaryFor($('supplementary-rank').value),sources=obj(bundle.sources),rows=Object.values(sources),root=reset('supplementary-sources');
 if(!rows.length){empty(root,'本报告未读取补充来源。');return;}
 table(root,['来源','状态','原始行数','无效行数','范围'],rows.map(s=>[s.file,supplementaryStatus(s.status),s.row_count,s.invalid_row_count,'原导出范围；未按 canonical Step 筛选']));
 details(root,'来源路径、SHA256、表头与解析问题',rows.map(s=>({file:s.file,source:s.source,columns:s.columns,missing_columns:s.missing_columns,issues:s.issues})));
 const metadata=reset('supplementary-device-metadata');table(metadata,['驱动原始值','CANN','设备 ID','AI Core / Vector Core','AIC / AIV 频率原始值'],array(obj(bundle.device_metadata).records).filter(r=>r.status==='available').flatMap(r=>array(r.devices).map(d=>[r.driver_version_raw??'未记录',r.cann_version??'未记录',d.id,d.ai_core_num+' / '+d.aiv_num,d.aic_frequency+' / '+d.aiv_frequency])));note(metadata,'保留采集元数据原值；未推断驱动发行版本、频率单位或芯片峰值。');details(metadata,'元数据与来源',bundle.device_metadata);
 const coverage=obj(bundle.device_coverage),cp=reset('supplementary-task-coverage');table(cp,['任务 CSV 行数','Trace 设备任务数','唯一匹配数','未知任务类型','覆盖状态'],[[coverage.row_count??'未采集',coverage.trace_task_count??'—',coverage.matched_count??'—',array(coverage.unknown_task_types).join(', ')||'无',coverage.coverage_verified?'已导出任务覆盖核验通过':'未完全核验']]);note(cp,'逐 Step Free 使用全部已导出 stream 的活动并集，包含其他 Step 和未归属活动；不将等待标记、事件管理或图执行包络作为计算忙碌。它不代表硬件整体空闲认证。');details(cp,'匹配与覆盖证据',Object.fromEntries(Object.entries(coverage).filter(([k])=>k!=='samples')));
 table(reset('supplementary-missing-data'),['指标','状态','现有证据 / 缺口','补齐条件'],array(bundle.missing_data).map(r=>[r.metric,supplementaryGapStatus(r.status),r.reason,r.next_action]));
 renderCaptureSources(bundle);
 const signatures=obj(bundle.kernel_signatures);table(reset('supplementary-signatures'),['字段','非空行数','Kernel CSV 总行数'],Object.entries(obj(signatures.nonempty_fields)).map(([field,n])=>[field,n,signatures.row_count]));
 note($('supplementary-signatures'),'非空列可能包含可选张量空项或 DT_UNDEFINED；不表示每个参数签名完整。唯一匹配状态：'+text(signatures.matching_counts));
 const kv=obj(bundle.kv_tensors),groups=new Map();for(const row of array(kv.rows)){const key=JSON.stringify([row.role,row.parameter,row.shape,row.dtype,row.format]);if(!groups.has(key))groups.set(key,{...row,count:0,steps:new Set()});const g=groups.get(key);g.count++;g.steps.add(row.step_id);}const kp=reset('supplementary-kv');table(kp,['模型','参数','存储 Shape','Dtype / Format','观测次数','覆盖 Step'],[...groups.values()].map(g=>[g.role==='main'?'Target':'Draft',g.parameter,text(g.shape),g.dtype+' / '+g.format,g.count,g.steps.size]));note(kp,'来自已核验 Attention 算子的输入参数；存储容量不是有效上下文长度，结果不覆盖全部 KV 组件。');details(kp,'KV 参数来源契约与缺口',{status:kv.status,sources:kv.sources,policy:kv.policy,issues:kv.issues});
 const host=array(obj(sources.host_operators).rows);table(reset('supplementary-host'),['算子','输入 Shape','记录数','Host Self 累计','Host Total 累计'],host.map(x=>[x.name,x.input_shapes??'未采集',x.count,supplementaryUs(x.host_self_us),supplementaryUs(x.host_total_us)]));
 const labels={graph_dispatch:'图执行下发',kernel_dispatch:'Kernel 下发',copy:'拷贝/填充',synchronization:'同步等待',event_management:'事件管理',operator_api:'算子 API',other:'其他层级/类型'};
 table(reset('supplementary-api'),['API','层级','类别','调用次数','累计','平均','最小','最大'],array(obj(sources.apis).rows).map(x=>[x.name,x.level??'未提供',labels[x.category]||x.category,x.count??'未提供',...['total_us','avg_us','min_us','max_us'].map(k=>supplementaryUs(x[k]))]));
 const reconciliation=array(bundle.dispatch_reconciliation);table(reset('supplementary-reconciliation'),['API','CSV 次数','Trace 唯一 API 数','CSV 累计','已关联 API 累计','对照'],reconciliation.map(x=>[x.name,x.csv_count,x.linked_count,supplementaryUs(x.csv_total_us),supplementaryUs(x.linked_total_us),({equal:'同次数、累计耗时一致',differs:'同次数但耗时有差异',linked_subset_or_scope_difference:'已关联子集或范围不同'})[x.status]]));
 note($('supplementary-reconciliation'),'Trace 按 API 事件 ID 去重；一个下发 API 关联多个设备事件仍只计一次。这里只覆盖已关联下发子集。');
 table(reset('supplementary-free'),['导出 Step','状态','Computing','Communication','Overlapped','Free','Stage','Bubble','Preparing'],array(obj(sources.exporter_free).rows).map(x=>[x.exporter_step||'未提供','原导出范围，未映射 canonical Step',...['Computing','Communication','Overlapped','Free','Stage','Bubble','Preparing'].map(k=>supplementaryUs(obj(x.metrics_us)[k]))]));
 const downloads=reset('supplementary-downloads'),prefix=array(D.supplementary_reports).length?'ranks/'+bundle.rank_id+'/':'';
 for(const [label,file]of [['完整补充证据','supplementary_data.json'],['入口输入 CSV','entry_inputs.csv'],['KV 张量 CSV','kv_tensors.csv'],['逐 Step 阶段 CSV','phase_samples.csv'],['设备间隙 CSV','device_gaps.csv'],['缺项清单 CSV','missing_data.csv'],['Host 算子 CSV','host_operator_summary.csv'],['API CSV','host_api_summary.csv'],['导出器 Free CSV','exporter_free.csv']])link(downloads,label,prefix+file);
}
function initializeSupplementary(){const rows=supplementaryReports();structureSelect('supplementary-rank',rows.map(r=>[String(r.rank_id),'Rank '+r.rank_id]));$('supplementary-rank').addEventListener('change',renderSupplementary);renderSupplementary();}
'''
