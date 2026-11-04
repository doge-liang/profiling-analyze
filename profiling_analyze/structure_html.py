"""Report navigation, declared test context and rank/layer drilldowns."""
from .phase_trace_html import TRACE_CSS, TRACE_CONTROLS, TRACE_JS
from .throughput_html import THROUGHPUT_HTML, THROUGHPUT_JS
from .overview_trace_html import OVERVIEW_TRACE_CSS, OVERVIEW_TRACE_HTML, OVERVIEW_TRACE_JS
from .overview_mean_timeline import MEAN_TIMELINE_JS

STRUCTURE_CSS = r'''
.layout{grid-template-columns:minmax(0,1fr)}#chapter-toolbar{justify-content:center}#chapter-toolbar nav{display:flex!important;position:static;flex-wrap:wrap;gap:8px;align-items:center;max-width:1440px;width:100%}#chapter-toolbar nav a{border:0;border-radius:6px;padding:8px 14px;background:#f2f6fb;color:#355c88}#chapter-toolbar nav a:hover{background:#e3eefc;color:#174f9d}.chapter-range-status{color:var(--muted);font-size:13px;margin:4px 0 14px}.chapter-controls{background:#f5f8fc;padding:12px;border-radius:7px;scroll-margin-top:90px}.chapter-controls select{max-width:320px}
.phase-lane{display:grid;grid-template-columns:65px repeat(5,minmax(130px,1fr));gap:8px;min-width:800px;margin:10px 0;align-items:stretch}
.phase-block{border:1px solid #93b5d9;border-radius:7px;padding:12px;background:#eef5ff;font-size:12px}
.phase-block strong,.phase-block small{display:block}.phase-block small{color:#60728a;margin-top:6px}
.phase-block.missing{border:2px dashed #99aac0;background:repeating-linear-gradient(135deg,#f5f8fc,#f5f8fc 8px,#edf2f8 8px,#edf2f8 16px)}
.phase-block.na{border:1px dashed #b7bec8;background:#f5f5f5;color:#6d7580}.phase-block.free{background:#f4f5f7}
.structure-controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:12px 0}.structure-controls label{display:flex;gap:7px;align-items:center}
.structure-controls select{padding:6px;border:1px solid #bdccdd;border-radius:6px;max-width:320px}.structure-table button{font:inherit;background:none;border:0;color:#2366c8;cursor:pointer;text-align:left}
.structure-missing{border-bottom:1px dashed #99aac0;color:#60728a}.structure-bars{display:grid;gap:7px;margin:12px 0}.structure-bar{display:grid;grid-template-columns:minmax(170px,1fr) 2fr 100px;gap:12px;align-items:center;font-size:12px}.structure-track{height:14px;background:#f0f4f9;border-radius:3px}.structure-track span{height:100%;display:block;background:#2366c8;border-radius:3px}.structure-track.missing{border:1px dashed #99aac0}
.structure-section .table-wrap{max-height:600px}.structure-section th{position:sticky;top:0}.structure-legend{font-size:12px;color:#60728a}.structure-legend .key{display:inline-block;width:24px;height:12px;border:2px dashed #99aac0;background:#edf2f8;vertical-align:middle;margin-right:6px}
#test-software-summary table,#test-workload-summary table{table-layout:fixed;min-width:760px}#test-software-summary th:first-child,#test-workload-summary th:first-child{width:19%}#test-software-summary th:nth-child(2),#test-workload-summary th:nth-child(2){width:28%}#test-software-summary th:nth-child(3),#test-workload-summary th:nth-child(3){width:14%}#test-software-summary td,#test-workload-summary td{overflow-wrap:anywhere}
.structure-bar>span:first-child{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.structure-track{min-width:0}#layer-operator-heatmap table{table-layout:fixed;min-width:850px}#layer-operator-heatmap th:first-child{width:60%}#layer-operator-heatmap td:not(:first-child){white-space:nowrap}
#overview-statistics .overview-stage-group th{background:#eaf1fa;text-align:left;color:#234e75;font-size:14px;padding-top:13px;padding-bottom:13px}#overview-statistics .stage-metric-missing td{border-bottom-style:dashed}#overview-statistics th:first-child{min-width:210px}
#layer-statistics table{table-layout:fixed;min-width:1560px}#layer-statistics th:first-child,#layer-statistics td:first-child{width:240px;min-width:240px;position:sticky;left:0;background:white;z-index:1;border-right:1px solid var(--line)}#layer-statistics th:first-child{background:#f2f6fb;z-index:2}#layer-statistics td:not(:first-child){white-space:nowrap}#layer-statistics .layer-name{display:flex;flex-direction:column;gap:5px;white-space:nowrap;font-size:14px}#layer-statistics .layer-name small{font-size:12px;color:var(--muted)}
#layer-statistics .table-wrap::-webkit-scrollbar{height:10px;width:10px}#layer-statistics .table-wrap::-webkit-scrollbar-track{background:#eef2f7}#layer-statistics .table-wrap::-webkit-scrollbar-thumb{background:#a6b7cc;border-radius:5px}
.structure-bar>button{min-width:0;overflow-wrap:anywhere;white-space:normal;text-align:left;border:0;background:transparent;color:var(--blue);font:inherit;cursor:pointer;padding:3px 0}.structure-bar [aria-pressed=true],#layer-operator-heatmap [aria-pressed=true]{font-weight:700;text-decoration:underline}.structure-bar[data-selected=true],#layer-operator-heatmap tr[data-selected=true]{background:#edf5ff}.structure-bar:has(button){grid-template-columns:minmax(240px,1.2fr) minmax(100px,2fr) 100px}#layer-operator-heatmap .operator-button{overflow-wrap:anywhere}
.operator-signature-detail{margin:12px 0 22px;padding:16px;background:#f5f8fc;border-left:3px solid var(--blue);scroll-margin-top:100px}.operator-signature-detail h4{font-size:15px;margin:0 0 10px;overflow-wrap:anywhere}.operator-signature-detail table{table-layout:fixed}.operator-signature-detail th:first-child{width:180px}.operator-signature-detail td{white-space:pre-wrap;overflow-wrap:anywhere}.report-details{border-top:1px solid var(--line);margin:20px 0 0;padding:14px 0 0}.report-details>summary{font-size:15px;font-weight:650}.report-detail-content{padding-top:14px;min-width:0}.report-detail-content h3{font-size:17px}.report-detail-content h4{font-size:14px}.overall-operator-details{margin-top:28px}#layer-analysis .overall-operator-details .table-wrap{max-height:none}@media(max-width:650px){.structure-bar:has(button){grid-template-columns:minmax(130px,1.2fr) minmax(50px,1fr) 85px;gap:8px}.operator-signature-detail th:first-child{width:110px}}
#rank-step-table .table-wrap{max-height:340px}#rank-step-table tr[data-selected=true]{background:#edf5ff}#rank-step-table button[aria-pressed=true]{font-weight:700;text-decoration:underline}#rank-step-timeline{max-height:650px;overflow:auto}
'''

STRUCTURE_CSS += TRACE_CSS + OVERVIEW_TRACE_CSS

CONDITIONS_HTML = r'''<section id="test-conditions" class="structure-section"><h2>部署与测试条件</h2>
<p id="test-case-description"></p><h3>模型与部署</h3><div id="test-condition-summary"></div>
<h3>软件版本与依据</h3><div id="test-software-summary"></div>
<h3>请求负载与生成配置</h3><div id="test-workload-summary"></div>
<details><summary>模型配置、网络输入与来源</summary><div id="test-condition-details"></div></details>
<div id="test-condition-conflicts"></div></section>'''

DETAIL_PHASE_HTML = r'''<details id="rank-phase-trace" class="report-details"><summary>所选 Step 的 Host / NPU 阶段时间线与模型定位</summary>
__PHASE_TRACE_CONTROLS__
<div id="pipeline-phases" class="chart"></div><div id="phase-trace-selection"></div><details><summary>所选 Rank 的阶段耗时明细</summary><div id="pipeline-phase-table"></div></details>
<details><summary>模型执行范围技术明细</summary><h3>平均执行跨度（各项独立统计）</h3><div id="pipeline-averages"></div>
<p class="note">执行跨度从已关联 forward 的最早开始计至最晚结束，包含活动和间隙。统计阶段独占耗时需核验 Input Prepare、Sampling / Verify 的边界。Tokenizer / Detokenizer 按请求统计。</p></details>
<details id="dp-sync-method"><summary>Step / 模型划分依据与同步统计</summary><p id="dp-sync-counts" class="note"></p><div id="dp-sync-statistics"></div>
<p class="note">DP 同步通过 CPU 通信组协调 token 数和图执行模式。同步函数包含 all_reduce 及等待，三项耗时存在包含关系；模型内 MoE 通信在 NPU 侧统计。</p>
<p class="note">源码路径参考顺序：Target DP 同步 → Target 执行与 logits → 接受/拒绝采样 → Draft DP 同步 → 草稿生成。模型计算耗时使用关联 NPU 事件。</p>
<label>查看 Step <select id="dp-sync-step"></select></label><div id="dp-sync-timeline" class="chart"></div><div id="dp-sync-evidence"></div></details></details>'''.replace('__PHASE_TRACE_CONTROLS__', TRACE_CONTROLS)

PIPELINE_HTML = THROUGHPUT_HTML + OVERVIEW_TRACE_HTML

DRILLDOWN_HTML = r'''<section id="rank-analysis" class="structure-section"><h2>Rank / Step 分析</h2>
<div class="structure-controls chapter-controls"><label>Rank <select id="detail-rank"></select></label><label>统计范围 <select id="detail-step"></select></label><label>模型范围 <select id="detail-scope"><option value="model">全部（Target + Draft）</option><option value="main">Target</option><option value="draft">Draft</option></select></label></div><p id="detail-range-status" class="chapter-range-status" role="status"></p>
<h3>数据表</h3><p class="note">按当前 Rank 和统计范围计算 Step 平均耗时、累计耗时及最大/最小值。点击表中 Step 或下方选择框查看单轮明细。</p>
<div id="rank-step-summary"></div><div id="rank-step-table" class="structure-table"></div>
<h3>所选 Step 耗时与占比</h3><div class="structure-controls"><label>选择 Step 查看 <select id="rank-detail-step"></select></label></div><div id="rank-step-breakdown"></div>
<h3>时间线</h3><p id="rank-step-timeline-context" class="note"></p><div id="rank-step-timeline" class="chart"></div>
<details id="rank-supporting-details" class="report-details"><summary>辅助明细与统计依据</summary>
<details><summary>所选 Step 的模型入口输入与 Token 位置数</summary><div id="model-entry-inputs"></div><div id="model-entry-evidence"></div></details>
<details><summary>所选 Step 的阶段耗时、输出等待与设备间隙</summary><div id="phase-evidence"></div></details>
<p class="note">计算、通信时间分别取设备事件区间的并集。通信计算掩盖时间取两者交集，已包含在计算和通信时间中；计算 + 通信 − 掩盖时间为二者合并后的活动时间。Free 按当前模型窗口内已核验的全部 stream 任务补集计算。访存时间需独立测量，MTE 计数器不能直接替代。</p></details></section>
<section id="layer-analysis" class="structure-section"><h2>模型层与算子分析</h2>
<div class="structure-controls chapter-controls"><label>Rank <select id="layer-rank"></select></label><label>Step 范围 <select id="layer-step"></select></label><label>模型范围 <select id="layer-role"><option value="main">Target</option><option value="draft">Draft</option><option value="model">全部（Target + Draft）</option></select></label><label>层 <select id="layer-id"></select></label></div><p id="layer-range-status" class="chapter-range-status" role="status"></p>
<p class="note">横向滚动可查看全部指标，层名固定在左侧。</p><div id="layer-statistics" class="structure-table"></div><p id="layer-coverage" class="note"></p>
<div id="layer-flow-panel"><h3>层内执行流</h3><label>调用 <select id="layer-call"></select></label><div id="layer-flow" class="chart"></div>
<p class="note">各 stream 使用所选调用的设备时间轴。判断任务依赖和通信阻塞方式需调用链证据；通信计算重叠按区间交集统计。</p></div>
<h3>算子耗时</h3><p id="layer-operator-context" class="note"></p><p class="note">点击算子名查看下方统一详情。同名算子的不同签名分别统计。</p><div id="layer-operator-duration"></div>
<h3>算子资源</h3><div class="structure-controls"><label>显示方式 <select id="layer-resource-view"><option value="table">热力表格</option><option value="bars">排序条形图</option></select></label><label id="layer-resource-metric">指标 <select id="layer-resource"><option value="cube">Cube</option><option value="vector">Vector</option><option value="hbm">HBM（MTE ratio）</option><option value="communication">通信耗时占比</option></select></label></div>
<div id="layer-operator-heatmap"></div><div id="layer-operator-contribution" hidden></div>
<div id="operator-detail" class="operator-signature-detail" hidden aria-live="polite"></div><div id="operator-evidence-links" class="links"></div>
<details id="operator-auxiliary" hidden><summary>辅助类别（MODEL kernel 分母之外）</summary><div id="operator-auxiliary-table"></div></details>
<p class="note">表格与条形图使用同一组数据。Cube / Vector / HBM ratio 按有效 kernel 时长加权，使用原始百分比尺度，不对各算子 ratio 求和。通信耗时占比 = 通信类 kernel 累计耗时 ÷ 当前范围已匹配算子累计耗时；融合通信计入整个 kernel。MFU 和通信字节缺少数据时留空。</p>
<details><summary>全部算子统计</summary><div id="layer-operator-table"></div></details><div id="cross-rank-operators"></div></section>'''

DRILLDOWN_HTML = DRILLDOWN_HTML.replace('<details id="rank-supporting-details"', DETAIL_PHASE_HTML + '<details id="rank-supporting-details"', 1)

STRUCTURE_JS = r'''
const structureState={rank:null,step:null,layer:null,call:null,operator:null,operatorContext:null};
function structureRanks(){return array(D.rank_timing_reports).length?D.rank_timing_reports:[{rank_id:meta.rank_id||'local',steps:D.steps,views:D.views,drilldown:D.drilldown}];}
function structureReport(id){return structureRanks().find(r=>r.rank_id===id)||structureRanks()[0];}
function structureDetail(r){return r.drilldown||{steps:[],calls:[],definitions:[],phase_catalog:obj(D.drilldown).phase_catalog};}
function structureSelect(id,options){const e=$(id),old=e.value;e.replaceChildren();for(const [key,label]of options){const o=create('option',label);o.value=key;e.append(o);}if(options.some(o=>o[0]===old))e.value=old;}
function structureSteps(r,selection){return array(r.steps).filter((s,i)=>selection==='all'||selection==='overview'?(selection==='all'||!(s.is_first||i===0)):s.step_id===selection);}
function structureStepOptions(prefix){const r=structureReport($(prefix+'-rank').value);structureSelect(prefix+'-step',[['overview','概览（排除首轮）'],['all','全部 Step'],...array(r.steps).map(s=>[s.step_id,s.step_id])]);return r;}
function structureStats(values){const valid=values.filter(v=>numeric(v)!==null);return {count:valid.length,total:valid.length?valid.reduce((a,b)=>a+Number(b),0):null,mean:valid.length?valid.reduce((a,b)=>a+Number(b),0)/valid.length:null,min:valid.length?Math.min(...valid):null,max:valid.length?Math.max(...valid):null};}
function structureTime(x){return numeric(x)===null?'':ms(x);}
function structurePct(x,den){return numeric(x)===null||!den?'':fmt(100*x/den)+'%';}
function structureMissing(reason){const el=create('span','未测量','structure-missing');el.title=reason||'缺少独立测量记录';return el;}
function structureBars(id,rows,maximum){const parent=reset(id),valid=rows.map(r=>numeric(r.value)).filter(x=>x!==null),max=maximum??Math.max(1,...valid);for(const row of rows.slice(0,20)){const line=create('div',undefined,'structure-bar'),track=create('div',undefined,'structure-track'+(numeric(row.value)===null?' missing':'')),label=row.operator?structureOperatorButton(row.operator,row.choose):create('span',row.label);label.title=row.label;if(row.operator)line.dataset.operatorRow=row.operator.key;line.append(label);if(numeric(row.value)!==null){const bar=create('span');bar.style.width=Math.max(0,Math.min(100,100*row.value/max))+'%';track.append(bar);}line.append(track,create('span',numeric(row.value)===null?'':row.unit==='%'?fmt(row.value)+'%':ms(row.value)));parent.append(line);}if(rows.length>20)note(parent,'图中显示前 20 项；全部算子及签名见明细表。');}
function structureOperatorButton(op,choose){const button=create('button',op.name,'operator-button');button.type='button';button.dataset.layerOperator=op.key;button.setAttribute('aria-pressed',String(structureState.operator===op.key));button.setAttribute('aria-label',op.name+'：查看完整签名');button.addEventListener('click',()=>choose(op.key));return button;}
function structureConditions(){
 const c=obj(D.test_conditions),m=obj(c.models),target=obj(m.target),draft=obj(m.draft),deployment=obj(c.deployment),workload=obj(c.workload),spec=obj(c.speculation),execution=obj(c.execution),hw=obj(c.hardware),run=obj(D.parameters),runtime=obj(c.runtime_model_config||D.model_config),software=obj(c.software),capture=obj(D.capture);
 const mode=({dummy:'Dummy load · 静态模型基准测试',weights:'加载模型权重',unknown:'加载方式未确认'})[obj(c.case).load_mode||(run['--load-format']==='dummy'?'dummy':null)]||'加载方式未提供';
 $('test-case-description').textContent=[obj(c.case).name,obj(c.case).purpose,mode].filter(Boolean).join(' · ');
 const v=x=>x===null||x===undefined?'未提供':typeof x==='boolean'?(x?'是':'否'):text(x);
 const batch=workload.batch_size??obj(meta.batch_size).value,batchScope=workload.batch_scope??obj(meta.batch_size).scope;
 const perDP=/每\s*DP|^per_dp$/i.test(String(batchScope||'')),positive=x=>numeric(x)!==null&&Number.isInteger(Number(x))&&Number(x)>0;
 const globalDP=deployment.dp??run['--data-parallel-size'],localDP=deployment.dp_local??run['--data-parallel-size-local'];
 const batchNotes=perDP&&positive(batch)?['按每 DP '+batch+' 条序列测算']:['作用范围：'+v(batchScope)];
 if(perDP)for(const [label,total,dp] of [['全局',workload.global_analysis_batch,globalDP],['本节点',workload.local_analysis_batch,localDP]])if(positive(total))batchNotes.push(label+' '+total+(positive(batch)&&positive(dp)&&Number(total)===Number(batch)*Number(dp)?'（'+batch+' × '+dp+' DP）':''));
 const batchDescription=batchNotes.length>1?batchNotes[0]+'；'+batchNotes.slice(1).join('，')+'。':batchNotes[0]+'。';
 const isDSpark=(spec.method??obj(run['--speculative-config']).method)==='dspark',draftLayers=draft.num_hidden_layers??spec.draft_layers??obj(c.runtime_derived_config).dspark_layer_count;
 const mtpLayers=spec.mtp_layers??(isDSpark?draftLayers:target.num_nextn_predict_layers??runtime.num_nextn_predict_layers);
 const draftLayerValue=isDSpark&&draftLayers!=null&&mtpLayers!=null&&String(draftLayers)!==String(mtpLayers)?'Draft '+v(draftLayers)+' / MTP '+v(mtpLayers)+'（配置不一致）':isDSpark?mtpLayers:draftLayers;
 const draftMode=spec.draft_mode??(typeof obj(run['--speculative-config']).enforce_eager==='boolean'?(obj(run['--speculative-config']).enforce_eager?'Eager':'非强制 Eager'):null);
 let executionMode=execution.mode??(obj(run['--compilation_config']).cudagraph_mode?'Target '+run['--compilation_config'].cudagraph_mode:run['--enforce-eager']===true?'Target Eager':null);
 if(draftMode&&!/draft/i.test(String(executionMode||'')))executionMode=[executionMode,'Draft '+draftMode].filter(Boolean).join('；');
 if(run['--async-scheduling']===true&&!/async-scheduling/i.test(String(executionMode||'')))executionMode=[executionMode,'async-scheduling'].filter(Boolean).join('；');
 const rows=[
  ['模型配置',target.model_type??target.architectures??runtime.model_type,'用户模型配置 / 运行配置'],
  ['Target 层数',target.num_hidden_layers??runtime.num_hidden_layers,'模型配置层数；算子层归属需执行记录'],
  [isDSpark?'Draft 层数（DSpark MTP）':'Draft 层数',draftLayerValue,draft.num_hidden_layers!=null||spec.draft_layers!=null||spec.mtp_layers!=null?'模型 / 投机配置；配置不一致时分别展示':obj(c.runtime_derived_config).dspark_layer_count!=null?'源码推定：已核验运行配置；不使用 num_nextn_predict_layers 推断 DSpark 层数':'未提供层数依据'],
  ['DP / EP / TP / PP',[deployment.dp??run['--data-parallel-size'],deployment.ep,deployment.tp??run['--tensor-parallel-size'],deployment.pp??run['--pipeline-parallel-size']].map(v).join(' / '),'部署配置；缺失维度标为未提供'],
  ['硬件 / 卡数 / 节点数',[hw.name??hw.chip,hw.device_count,hw.node_count].map(v).join(' / '),'本次部署的硬件型号与规模'],
  ['算力规格（TFLOPS）',obj(hw.performance).peak_tflops??obj(D.hardware).peak_tflops,'配置峰值，用于性能估算'],
  ['MTP / 投机解码',spec.enabled===false?'未启用':spec.method??obj(run['--speculative-config']).method,'配置'],
  ...(!isDSpark?[['MTP 配置层数',mtpLayers,'模型 / 投机配置字段；与 Draft 模型层数分别记录']]:[]),
  ['候选 token 数',v(spec.num_speculative_tokens??obj(run['--speculative-config']).num_speculative_tokens),'投机配置 num_speculative_tokens'],
  ['执行模式（Target / Draft）',executionMode,'启动配置：Target、Draft 与异步调度合并展示'],
  ['每 DP 调度序列上限',run['--max-num-seqs'],'调度容量；实际 Batch 需运行记录'],
  [perDP?'每 DP Batch size（条序列）':'Batch size（条序列）',batch,batchDescription],
  ['模型网络输入',array(workload.network_inputs).length?workload.network_inputs:supplementaryInputSummary(),'配置声明与入口执行观测分列；观测详情见 Rank / Step 分析'],
  ['采集驱动原始版本值',[...new Set(supplementaryReports().flatMap(r=>array(obj(r.device_metadata).records).filter(x=>x.status==='available').map(x=>x.driver_version_raw)).filter(x=>x!=null))].join(' / ')||null,'设备采集元数据 drvVersion；不推断发行版本名称'],
  ['Attention KV 存储精度（已观测子集）',supplementaryKVSummary(),'实际算子输入签名；完整缓存组件精度分别核验'],
  ['采集 / 分析范围',obj(c.capture).description??(text(meta.rank_id)+'；'+array(D.steps).length+' 个已识别 Step'),'默认排除首轮；预热范围需运行记录确认']];
 table(reset('test-condition-summary'),['测试条件','值','说明'],rows.map(([label,val,basis])=>[label,v(val),basis]));
 const versionRows=[['CANN','cann','cann_version'],['torch_npu','torch_npu','torch_npu_version']].map(([label,key,field])=>{
  const observed=capture[field],declared=software[key],conflict=observed!=null&&declared!=null&&String(observed)!==String(declared);
  return [label,v(observed??declared),observed!=null?'采集元数据':declared!=null?'测试条件':'未提供',observed!=null?'profiler_info.'+field+'（Rank '+v(capture.rank_id??meta.rank_id)+'）'+(conflict?'；测试条件另记 '+v(declared)+'，存在差异':''):declared!=null?'已记录在测试条件中；报告未附对应采集版本字段':'缺少版本记录'];
 });
 versionRows.push(['推理引擎',v(software.inference_engine),software.inference_engine==null?'未提供':/启动脚本|启动配置/.test(String(software.inference_engine))?'启动配置':'测试条件','版本声明；不等同于已核实的安装包版本']);
 for(const [label,key,basis,description] of [['vLLM 源码提交','vllm_source_commit','源码记录','用户指定本地源码的 Git HEAD'],['vLLM-Ascend 源码提交','vllm_ascend_source_commit','源码记录','用户指定本地源码的 Git HEAD'],['vLLM-Ascend 生成版本','vllm_ascend_generated_version','源码推定','_version.py 生成值；不作为已安装包版本认证']])if(software[key]!=null)versionRows.push([label,v(software[key]),basis,description]);
 const softwarePanel=reset('test-software-summary');table(softwarePanel,['软件 / 版本项','记录值','依据类型','来源与限定'],versionRows);if(software.version_note)note(softwarePanel,software.version_note);
 const defaults=obj(workload.load_tool_confirmed_defaults),generation=obj(workload.generation),loadRows=[
  ['压测工具',workload.load_tool,'启动配置','本次压测入口 / 工具路径'],
  ['输入 / 输出长度（token）',[workload.input_length??defaults.input_len,workload.output_length??defaults.output_len].map(v).join(' / '),'启动配置','配置长度；实际请求长度与生成长度需请求结果'],
  ['客户端并发',workload.concurrency??defaults.concurrency,'启动配置','压测并发配置；不等同于每 DP Batch 或实测在途请求数'],
  ['请求数',workload.request_count??defaults.data_num,'启动配置','配置请求数；不等同于成功完成请求数'],
  ['请求速率参数',workload.request_rate??defaults.request_rate,'启动配置','request_rate 原始参数值；不作为实测请求速率'],
  ['客户端预热请求数',workload.client_warmup_requests,'启动配置','压测端预热设置；不用于认定模型预热范围']];
 for(const [label,key] of [['数据集类型','dataset_type'],['测试模式','test_type'],['重复次数','repeat'],['前缀测试','prefix_test'],['重复率参数','repeat_rate']])if(defaults[key]!=null)loadRows.push([label,defaults[key],'启动配置','用户确认的压测默认参数：'+key]);
 for(const [label,key] of [['Temperature','temperature'],['忽略 EOS','ignore_eos']])if(generation[key]!=null)loadRows.push([label,generation[key],'启动配置','生成参数：'+key]);
 const loadPanel=reset('test-workload-summary');table(loadPanel,['负载 / 生成参数','配置值','依据类型','说明'],loadRows.map(([label,val,basis,description])=>[label,v(val),val==null?'未提供':basis,description]));if(workload.load_tool_evidence)note(loadPanel,workload.load_tool_evidence);
 const details=reset('test-condition-details');pre(details,{...c,run_parameters:D.parameters,capture_metadata:D.capture,estimate_hardware:D.hardware});link(details,'下载测试条件',assets.test_conditions_json);
 const conflicts=reset('test-condition-conflicts');for(const conflict of array(c.conflicts))note(conflicts,'配置差异：'+conflict.field+'；用户配置 '+text(conflict.supplied)+'；运行证据 '+text(conflict.runtime)+'。','notice warning');
 if(!Object.keys(target).length&&!Object.keys(runtime).length)note(conflicts,'请通过 --model-config 提供本次测试的模型 JSON。Dummy load 使用的静态配置也适用。','notice');
}
function structureRankPhases(r,selected){
 const d=structureDetail(r),ids=new Set(selected.map(s=>s.step_id)),root=reset('pipeline-phases'),rows=[];
 for(const side of ['host','npu']){for(const phase of array(d.phase_catalog||obj(D.drilldown).phase_catalog).filter(p=>p.side===side)){
  const definition=stageDefinition(side,phase.stage),samples=[...ids].map(sid=>stageMetricForReport(r,definition,sid,r.rank_id)),explicit=samples.some(s=>s.basis==='stage_record'||s.basis==='stage_record_missing');if(explicit)for(const sample of samples)if(sample.basis==='forward_span')sample.ns=null;const stats=structureStats(samples.map(s=>s.ns)),label=definition?.[1]||phase.label,basis=samples.some(s=>s.ns!==null&&s.basis==='forward_span')?'已关联模型 forward 的设备执行区间，包含内部间隙':definition?.[6]||phase.reason;
  const na=side==='npu'&&phase.stage==='draft'&&obj(obj(D.test_conditions).speculation).enabled===false&& !array(d.steps).some(s=>ids.has(s.step_id)&&s.scope==='draft'&&numeric(s.duration_ns)!==null);
  rows.push([side==='host'?'Host':'NPU',label,na?'不适用':stats.count?'部分观测':'未测量',structureTime(stats.mean),structureTime(stats.total),stats.count?stats.count+' / '+ids.size:'',basis]);
 }}
 renderPipelineTrace(r,selected);
 table(reset('pipeline-phase-table'),['侧','阶段','状态','平均耗时','累计耗时','覆盖 Step','说明 / 缺失数据'],rows);
 const values=['model','main','draft'].map(scope=>({label:({model:'MODEL 设备执行跨度',main:'Target forward 范围',draft:'Draft forward 范围'})[scope],value:structureStats(array(d.steps).filter(s=>ids.has(s.step_id)&&s.scope===scope).map(s=>s.duration_ns)).mean}));values.push({label:'Host execute → output',value:structureStats(selected.map(s=>s.host_duration_ns)).mean});structureBars('pipeline-averages',values);
 structureSyncSummary(r,ids);
}
function structureTimeline(id,detail){
 const parent=reset(id);if(!detail){empty(parent,'选择有起止时间的 Step 或层调用。');return;}
 const lanes=array(detail.lanes),start=detail.start_ns,end=detail.end_ns;
 if(start==null||end==null||!detail.clock_id){empty(parent,'缺少设备起止时间或统一时钟，时间线暂不可用。');return;}
 const a=BigInt(start),b=BigInt(end);if(b<a){empty(parent,'时间边界无效。');return;}const span=Number(b-a),scale=760/Math.max(1,span),actual=lanes.length?lanes:[{stream_id:'范围',category:'boundary',clock_id:detail.clock_id,intervals:[{start_ns:start,end_ns:end}]}];
 const s=svg(parent,1060,Math.max(105,actual.length*35+65),'设备执行流：'+detail.step_id);shape(s,'text',{x:230,y:18},'相对当前窗口起点 · '+text(detail.clock_id));shape(s,'text',{x:990,y:18,'text-anchor':'end'},ms(span));
 actual.forEach((lane,i)=>{const y=34+i*35,label=({compute:'计算',device_collective:'通信',fused_communication:'融合通信（含计算）',device_copy_unknown:'传输',boundary:'执行范围'})[lane.category]||'未分类任务';shape(s,'text',{x:5,y:y+15},'stream '+lane.stream_id+' · '+label);for(const interval of array(lane.intervals)){if(lane.clock_id!==detail.clock_id)continue;const left=BigInt(interval.start_ns),right=BigInt(interval.end_ns);if(right<left||left<a||right>b)continue;const width=Number(right-left)*scale;const color=lane.category==='compute'?'#2366c8':/collective|communication/.test(lane.category)?'#008978':'#a8b6c9';const rect=shape(s,'rect',{x:230+Number(left-a)*scale,y,width,height:20,fill:color,opacity:lane.category==='boundary'?0.3:1});shape(rect,'title',{},label+' · '+ms(Number(right-left))+' · '+interval.start_ns+' → '+interval.end_ns+' ns');}});
 note(parent,detail.step_id+'；原点 '+start+' ns。'+(lanes.length?'区间宽度按实测时长绘制。':'已知执行范围；缺少流内活动明细。'));
}
const structureMetricDefs=[['compute_union_ns','计算时间'],['communication_union_ns','通信时间'],['memory_ns','访存时间'],['communication_overlap_ns','通信计算掩盖时间'],['free_ns','Free']];
function structureRank(){
 const r=structureReport($('detail-rank').value),d=structureDetail(r),scope=$('detail-scope').value,selected=structureSteps(r,$('detail-step').value),ids=new Set(selected.map(s=>s.step_id)),byStep=new Map(array(d.steps).filter(s=>s.scope===scope).map(s=>[s.step_id,s])),items=selected.map(s=>byStep.get(s.step_id)||{step_id:s.step_id,scope,duration_ns:null}),stats=structureStats(items.map(s=>s.duration_ns));
 table(reset('rank-step-summary'),['有效 / 所选 Step','Step 平均耗时','累计耗时','最大 Step 耗时','最小 Step 耗时'],[[stats.count+' / '+ids.size,structureTime(stats.mean),structureTime(stats.total),structureTime(stats.max),structureTime(stats.min)]]);
 if(!structureState.rankStepRestored){if(!structureState.step)structureState.step=params.get('detailSelectedStep');structureState.rankStepRestored=true;}
 const detail=items.find(s=>s.step_id===structureState.step)||items[0];structureState.step=detail?.step_id||null;
 structureSelect('rank-detail-step',items.map(s=>[s.step_id,s.step_id]));$('rank-detail-step').value=structureState.step||'';$('rank-detail-step').disabled=!items.length;
 const list=table(reset('rank-step-table'),['Step','Step 耗时'],items.map(item=>{const button=create('button',item.step_id);button.type='button';button.dataset.stepId=item.step_id;button.setAttribute('aria-pressed',String(item.step_id===structureState.step));button.addEventListener('click',()=>{structureState.step=item.step_id;structureRank();});return [button,numeric(item.duration_ns)===null?structureMissing():structureTime(item.duration_ns)];}));
 [...list.querySelectorAll('tbody tr')].forEach((row,i)=>row.dataset.selected=String(items[i].step_id===structureState.step));
 const breakdown=reset('rank-step-breakdown'),modelLabel=({model:'全部（Target + Draft）',main:'Target',draft:'Draft'})[scope];
 if(detail){note(breakdown,'Rank '+r.rank_id+' · '+detail.step_id+' · '+modelLabel+'；本 Step 耗时 '+(numeric(detail.duration_ns)===null?'未测量':ms(detail.duration_ns))+'。占比以本 Step 当前模型范围的设备执行跨度为分母。');
  table(breakdown,['指标','时间','占比'],structureMetricDefs.map(([key,label])=>{const measured=value(obj(detail.metrics)[key]),n=key==='free_ns'&&measured===null?supplementaryScopedFree(r.rank_id,detail):measured;return [label,n===null?structureMissing():ms(n),structurePct(n,detail.duration_ns)];}));
  note(breakdown,'掩盖时间为计算与通信同时执行的时间，已包含在前两项中。缺少测量时显示“未测量”，占比留空。');
 }else empty(breakdown,'此统计范围没有 Step。');
 $('rank-step-timeline-context').textContent=detail?'Rank '+r.rank_id+' · '+detail.step_id+' · '+modelLabel+'；时间线与上方耗时明细使用同一 Step 和模型。':'';
 structureTimeline('rank-step-timeline',detail);
 const chosen=selected.filter(s=>s.step_id===structureState.step);supplementaryEntries(r,chosen,scope);supplementaryPhaseDetails(r,chosen);structureRankPhases(r,chosen);stepLatency();renderRankReference(r,chosen);chapterRangeStatus();persistSectionFilters();
}
function structureOperators(calls){
 const groups=new Map();for(const call of calls)for(const op of array(call.operators))for(const sig of array(op.signatures).length?op.signatures:[op]){
  const signature=['input_shapes','input_dtypes','input_formats','output_shapes','output_dtypes','output_formats'].map(k=>sig[k]??null),key=JSON.stringify([op.name,...signature]);
  if(!groups.has(key))groups.set(key,{key,name:op.name,signature,streams:[],signatureIds:[],count:0,duration_ns:0,ratios:{},communication_ns:0,communication_seen:false,evidence:[]});const row=groups.get(key);row.count+=sig.count||0;row.duration_ns+=sig.duration_ns||0;row.evidence.push({step_id:call.step_id||call.selection,forward_id:call.forward_id,source_event_ids:sig.source_event_ids||[],counters:sig.counters??null,estimates:sig.estimates??null,resource_ratios:sig.resource_ratios??null});
  if(sig.stream_id!==undefined&&sig.stream_id!==null&&!row.streams.includes(String(sig.stream_id)))row.streams.push(String(sig.stream_id));if(sig.signature_id&&!row.signatureIds.includes(sig.signature_id))row.signatureIds.push(sig.signature_id);
  for(const k of ['cube','vector','hbm']){const m=obj(obj(sig.resource_ratios)[k]),v=value(m),weight=numeric(obj(m.denominator).value);if(v!==null&&weight>0){const total=row.ratios[k]||(row.ratios[k]=[0,0]);total[0]+=v*weight;total[1]+=weight;}}
  const comm=value(obj(sig.resource_ratios).communication);if(comm!==null){row.communication_seen=true;row.communication_ns+=sig.duration_ns||0;}
 }
 const rows=[...groups.values()].sort((a,b)=>b.duration_ns-a.duration_ns),total=rows.reduce((s,r)=>s+r.duration_ns,0);for(const row of rows){for(const k of ['cube','vector','hbm'])row[k]=row.ratios[k]?row.ratios[k][0]/row.ratios[k][1]:null;row.communication=row.communication_seen&&total?100*row.communication_ns/total:null;}return rows;
}
function structureLayer(){
 const r=structureReport($('layer-rank').value),d=structureDetail(r),role=$('layer-role').value,ids=new Set(structureSteps(r,$('layer-step').value).map(s=>s.step_id)),definitions=array(d.definitions).filter(l=>role==='model'||l.scope===role),all=array(d.calls).filter(c=>ids.has(c.step_id)&&(role==='model'||c.scope===role));
 structureSelect('layer-id',[...definitions.map(l=>[l.id,l.label.replace('main','Target')]),['all','整体模型（含层外算子）']]);
 if(!structureState.layerRestored){restoreChapterChoice('layer-id','layerId');structureState.layerRestored=true;}
 const tableRoot=reset('layer-statistics');if(!definitions.length)empty(tableRoot,'缺少算子层归属。层分析需要运行结构和层标记，静态配置见“部署与测试条件”。');else table(tableRoot,['层','覆盖 Step','调用次数','累计跨度','每 Step 平均跨度','每次调用平均跨度','计算时间 / 占比','通信时间 / 占比','访存时间 / 占比','重叠时间 / 占比'],definitions.map(l=>{
  const calls=all.filter(c=>c.partition===l.id),covered=new Set(calls.map(c=>c.step_id)),stats=structureStats(calls.map(c=>c.duration_ns)),button=create('button',undefined,'layer-name');button.type='button';button.title=l.label;button.append(create('span',(l.scope==='main'?'Target':'Draft')+' 第 '+(l.layer_id+1)+' 层'),create('small','layer_id = '+l.layer_id));button.addEventListener('click',()=>{$('layer-id').value=l.id;structureLayer();});
  const metric=key=>{const vs=calls.map(c=>value(obj(c.metrics)[key]));if(!vs.length||vs.some(v=>v===null))return structureMissing();const total=vs.reduce((a,b)=>a+b,0);return ms(total)+' / '+structurePct(total,stats.total);};
  return [button,covered.size+' / '+ids.size,calls.length||'',structureTime(stats.total),structureTime(ids.size&&covered.size===ids.size?stats.total/ids.size:null),structureTime(stats.mean),metric('compute_union_ns'),metric('communication_union_ns'),metric('memory_ns'),metric('communication_overlap_ns')];
 }));
 const chosen=$('layer-id').value,calls=all.filter(c=>c.partition===chosen);$('layer-coverage').textContent='所选层：'+(chosen||'未提供')+'；'+new Set(calls.map(c=>c.step_id)).size+' / '+ids.size+' 个 Step 有已核验调用。每 Step 均值需覆盖所选 Step；每次调用均值按已观测调用计算。';
 structureSelect('layer-call',calls.map((c,i)=>[String(i),c.step_id+' · '+c.forward_id]));structureTimeline('layer-flow',calls[Number($('layer-call').value)]);
 const operatorCalls=structureOperatorCalls(r,ids,role,chosen,all),ops=structureOperators(operatorCalls),context=JSON.stringify([r.rank_id,$('layer-step').value,role,chosen]);if(structureState.operatorContext!==context){structureState.operator=null;structureState.operatorContext=context;}const choose=key=>{structureState.operator=key;structureSignatureSelection(ops);};
 $('layer-operator-context').textContent='Rank '+r.rank_id+' · '+($('layer-id').selectedOptions[0]?.textContent||'')+' · '+ids.size+' 个 Step。'+(chosen==='all'?'包含层内、层外和未归属到层的已匹配算子。':'仅含所选层已核验调用。')+'缺失资源计数器显示 —。';
 $('layer-flow-panel').hidden=chosen==='all';
 structureBars('layer-operator-duration',ops.map(o=>({label:o.name,value:o.duration_ns,operator:o,choose})));
 const heat=reset('layer-operator-heatmap'),heatTable=table(heat,['算子','Cube','Vector','HBM','通信耗时占比'],ops.map(o=>[structureOperatorButton(o,choose),...['cube','vector','hbm','communication'].map(k=>{const cell=create('span',o[k]===null?'':fmt(o[k])+'%');if(o[k]===null){cell.className='structure-missing';cell.title='未测量或不适用';cell.textContent='—';}else{cell.style.display='block';cell.style.padding='7px';cell.style.background='rgba(35,102,200,'+(0.05+Math.min(1,o[k]/100)*0.65)+')';}return cell;})]));[...heatTable.querySelectorAll('tbody tr')].forEach((row,i)=>row.dataset.operatorRow=ops[i].key);
 const metric=$('layer-resource').value;structureBars('layer-operator-contribution',ops.map(o=>({label:o.name,value:o[metric],unit:'%',operator:o,choose})).sort((a,b)=>(b.value??-1)-(a.value??-1)),100);
 structureSignatureSelection(ops);
 table(reset('layer-operator-table'),['算子','输入 shape / dtype / format','输出 shape / dtype / format','调用数','累计耗时','通信字节','MFU'],ops.map(o=>[structureOperatorButton(o,choose),o.signature.slice(0,3).map(text).join(' / '),o.signature.slice(3).map(text).join(' / '),o.count,ms(o.duration_ns),structureMissing('未采集通信字节'),structureMissing('缺少完整工作量与精度峰值覆盖')]));
 if(!ops.length)note($('layer-operator-duration'),'当前范围没有可用的算子明细。');
 structureResourceView();structureEvidenceLinks(r);
 const auxiliary=chosen==='all'?operatorCalls.flatMap(v=>array(v.auxiliary).map(o=>[v.selection||v.step_id,o.name,o.category,o.count,ms(o.duration_ns)])):[];$('operator-auxiliary').hidden=!auxiliary.length;table(reset('operator-auxiliary-table'),['Step','名称','类别','次数','累计耗时（独立口径）'],auxiliary);
 chapterRangeStatus();persistSectionFilters();
}
function initializeStructure(){
 $('rank-detail-step').addEventListener('change',()=>{structureState.step=$('rank-detail-step').value;structureRank();});
 $('dp-sync-step').addEventListener('change',()=>{const r=structureReport($('detail-rank').value);syncTimeline('dp-sync-timeline',array(syncData(r).anchors),$('dp-sync-step').value);});
 structureConditions();for(const prefix of ['detail','layer']){structureSelect(prefix+'-rank',structureRanks().map(r=>[r.rank_id,'Rank '+r.rank_id]));restoreChapterChoice(prefix+'-rank',prefix+'Rank');structureStepOptions(prefix);restoreChapterChoice(prefix+'-step',prefix+'Step');$(prefix+'-rank').addEventListener('change',()=>{structureStepOptions(prefix);if(prefix==='detail')structureState.step=null;({detail:structureRank,layer:structureLayer})[prefix]();});$(prefix+'-step').addEventListener('change',()=>({detail:structureRank,layer:structureLayer})[prefix]());}
 restoreChapterChoice('detail-scope','detailScope');restoreChapterChoice('layer-role','layerRole');restoreChapterChoice('layer-resource','layerMetric');
 restoreChapterChoice('layer-resource-view','layerResourceView');$('layer-resource-view').addEventListener('change',structureResourceView);
 $('detail-scope').addEventListener('change',structureRank);for(const id of ['layer-role','layer-id','layer-resource'])$(id).addEventListener('change',structureLayer);$('layer-call').addEventListener('change',()=>{const r=structureReport($('layer-rank').value),ids=new Set(structureSteps(r,$('layer-step').value).map(s=>s.step_id)),role=$('layer-role').value,calls=array(structureDetail(r).calls).filter(c=>ids.has(c.step_id)&&(role==='model'||c.scope===role)&&c.partition===$('layer-id').value);structureTimeline('layer-flow',calls[Number($('layer-call').value)]);});
 organizeReportChapters();initializeCrossOperators();
 initializeSupplementary();
}
function revealReportTarget(id){const target=$(({heatmap:'layer-operator-heatmap',contributions:'layer-operator-heatmap',signatures:'layer-analysis'})[id]||id);if(!target)return;for(let p=target.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;}
function organizeReportChapters(){
 const chapters=[['test-conditions','部署与测试条件'],['overview','整体耗时总览'],['rank-analysis','Rank / Step 分析'],['layer-analysis','模型层与算子分析']],nav=document.querySelector('nav'),main=document.querySelector('main');nav.replaceChildren();
 function fold(id,parent,label){const original=$(id),panel=create('details',undefined,'report-details');panel.hidden=original.hidden;panel.dataset.reportDetail=id;panel.append(create('summary',label));const content=create('div',undefined,'report-detail-content');content.id=id;content.hidden=original.hidden;const title=original.querySelector('h2'),heading=create('h3',label,'report-panel-title sr-only');title.replaceWith(heading);content.append(...original.childNodes);original.replaceWith(panel);panel.append(content);parent.append(panel);}
 fold('specifications',$('test-conditions'),'硬件规格与计算公式');fold('configurations',$('test-conditions'),'运行参数与输入来源');
 fold('resources',$('overview'),'资源实测与估算');fold('methods',$('overview'),'统计范围与口径');fold('validation',$('overview'),'数据核验与缺失项');
 const technical=create('details',undefined,'report-details');technical.append(create('summary','原始执行区间与间隙指标（技术明细）'));const technicalTable=create('div');technicalTable.id='technical-overview-statistics';technical.append(technicalTable);$('overview').append(technical);
 fold('tracing',$('rank-supporting-details'),'参考 Rank 原始时间线');
 const referenceNote=create('p',undefined,'note');referenceNote.id='rank-reference-note';$('rank-supporting-details').append(referenceNote);$('raw-step-latencies').open=false;$('rank-supporting-details').prepend($('raw-step-latencies'));
 const original=$('pareto'),comparison=create('div');comparison.id='pareto';comparison.hidden=original.hidden;
 original.querySelector('h2').replaceWith(create('h3','跨 Rank 算子比较'));comparison.append(...original.childNodes);original.remove();$('cross-rank-operators').append(comparison);
 for(const id of ['heatmap','contributions','signatures'])$(id).remove();
 chapters.forEach(([id,label],i)=>{const section=$(id);main.append(section);const heading=section.querySelector('h2');heading.replaceChildren(create('span',String(i+1).padStart(2,'0'),'section-number'),document.createTextNode(label));const a=create('a',String(i+1).padStart(2,'0')+' '+label);a.href='#'+id;nav.append(a);});
 for(const element of [$('overview-context'),$('overview-statistics'),$('overview-metric-definitions').closest('details'),$('stage-overview-trend')])if(element)$('overview').insertBefore(element,$('pipeline-summary'));
 $('chapter-toolbar').append(nav);
 const openHash=()=>{try{revealReportTarget(decodeURIComponent(window.location.hash.slice(1)));}catch(_){}};window.addEventListener('hashchange',openHash);openHash();
}
'''

STRUCTURE_JS = THROUGHPUT_JS + '\n' + TRACE_JS + '\n' + MEAN_TIMELINE_JS + '\n' + OVERVIEW_TRACE_JS + '\n' + STRUCTURE_JS

from .operator_detail_html import OPERATOR_DETAIL_JS
STRUCTURE_JS += '\n' + OPERATOR_DETAIL_JS
