"""Standalone device report: actual rank-local timelines, no external requests."""
import html
import json
from pathlib import Path
from .workload_html import report_styles
from .sticky_controls import STICKY_JS
from .device_charts import CHART_CSS, CHART_JS, OVERVIEW_CHARTS, CYCLE_CHARTS, STREAM_CHARTS, OPERATOR_CHARTS, LAYER_CHARTS
from .device_visual_data import build_rank_visual
from .device_overview import build_records, export_overview
from .device_overview_html import OVERVIEW_HTML as STATISTICS_HTML, OVERVIEW_CSS as STATISTICS_CSS, OVERVIEW_JS as STATISTICS_JS
from .device_speculation import scenario_defaults, export_scenario, SCENARIO_HTML, SCENARIO_CSS, SCENARIO_JS
from .katex_assets import install_assets, browser_tags


def render(report, directory=None):
    if directory is not None:
        install_assets(directory)
    conditions=report['test_conditions']
    target=conditions.get('models',{}).get('target',{})
    model_summary={k:target.get(k) for k in ('model_type','num_hidden_layers','hidden_size','n_routed_experts')}
    model_summary['compress_ratios']=target.get('compress_ratios',[])[:target.get('num_hidden_layers',0)]
    hardware=conditions.get('hardware',{});deployment=conditions.get('deployment',{})
    execution=conditions.get('execution',{});speculation=conditions.get('speculation',{})
    workload=conditions.get('workload',{});software=conditions.get('software',{})
    def value(x):
        return '未确认' if x is None else str(x)
    config_rows=[
        ('模型',value(target.get('model_type')),'用户确认的模型配置'),
        ('Target 层数',value(target.get('num_hidden_layers')),'模型配置层数；各层任务通过 Tracing 关联'),
        ('Draft 层数',value(speculation.get('draft_layers')),'DSpark Draft 的实际层数'),
        ('Target Attention 压缩比','['+', '.join(map(str,model_summary['compress_ratios']))+']','按当前模型层顺序'),
        ('硬件型号',value(hardware.get('name')),'本次部署的 NPU 型号'),
        ('节点数',value(hardware.get('node_count')),'本次部署的机器数量'),
        ('NPU 总数',value(hardware.get('device_count')),'本次部署的 NPU 数量'),
        ('DP',value(deployment.get('dp')),'数据并行规模'),
        ('TP',value(deployment.get('tp')),'张量并行规模'),
        ('EP',value(deployment.get('ep')),'专家并行规模'),
        ('PP',value(deployment.get('pp')),'流水线并行规模'),
        ('Target 执行方式',{'graph':'图编译 + 图重放'}.get(execution.get('target_mode'),value(execution.get('target_mode'))),'用户确认'),
        ('投机解码方法',value(speculation.get('method')),'本次使用的投机解码技术'),
        ('Draft 执行方式',{'eager':'Eager 即时执行'}.get(execution.get('draft_mode'),value(execution.get('draft_mode'))),'用户确认'),
        ('Batch size',value(workload.get('batch_size')),'本次分析的序列数量'),
        ('Batch 作用范围',value(workload.get('batch_scope')),'每 DP 实例、单卡或全局范围'),
        ('输入长度',value(workload.get('input_length')),'每请求的输入 token 数'),
        ('输出长度',value(workload.get('output_length')),'每请求配置的输出 token 数'),
        ('候选 token 数（每请求）',value(speculation.get('num_speculative_tokens')),'num_speculative_tokens；实际接受 token 数另行统计'),
        ('CANN 版本',value(software.get('cann')),'采集元数据'),
        ('torch_npu 版本',value(software.get('torch_npu')),'采集元数据'),
    ]
    config_table=''.join('<tr>'+''.join('<td>'+html.escape(text)+'</td>' for text in row)+'</tr>' for row in config_rows)
    overview=build_records(report,directory)
    if directory is not None:
        overview_summary=export_overview(overview,directory)
        export_scenario(conditions,overview_summary,directory)
    # Keep the UI payload bounded to statistics; raw source membership stays in files.
    ui=dict(ranks=[dict(rank_id=r['rank_id'],stats={k:v for k,v in r['stats'].items() if k not in ('cycles','top','overview_top')},
                       validation=r['validation'],supplementary_status=r['supplementary_status'],loaded=False)
                  for r in report['ranks']],validation=report['validation'])
    ui['overview']=overview
    ui['speculation_defaults']=scenario_defaults(conditions)
    # file:// classic scripts work offline without fetch/CORS. Load only the chosen
    # rank; the first rank is embedded so the report opens immediately.
    for i,rank in enumerate(report['ranks']):
        packed=pack_rank(rank)
        if i==0 or directory is None:
            ui['ranks'][i]=packed
        if directory is not None:
            path=Path(directory)/'ranks'/rank['rank_id']/'ui_data.js'
            path.write_text('window.registerDeviceRank('+json.dumps(rank['rank_id'])+','+encode(packed)+');',encoding='utf-8')
            if (path.parent/'device_events.csv').exists() and (path.parent/'kernels.csv').exists():
                build_rank_visual(path.parent,rank)
    page=TEMPLATE.replace('__CONFIG__',config_table).replace('__CONFIG_DETAILS__',html.escape(json.dumps(conditions,ensure_ascii=False,indent=2)))
    page=page.replace('__STYLE__',report_styles()+DEVICE_CSS+CHART_CSS+STATISTICS_CSS+SCENARIO_CSS).replace('__STICKY_JS__',STICKY_JS).replace('__DATA__',encode(ui))
    page=page.replace('__OVERVIEW_STATS__',STATISTICS_HTML).replace('__OVERVIEW_STATS_JS__',STATISTICS_JS)
    page=page.replace('__SPECULATION_PANEL__',SCENARIO_HTML).replace('__SPECULATION_JS__',SCENARIO_JS)
    page=page.replace('</head>',browser_tags()+'</head>',1)
    for key,value in [('__OVERVIEW_CHARTS__',OVERVIEW_CHARTS),('__CYCLE_CHARTS__',CYCLE_CHARTS),
                      ('__STREAM_CHARTS__',STREAM_CHARTS),('__OPERATOR_CHARTS__',OPERATOR_CHARTS),
                      ('__LAYER_CHARTS__',LAYER_CHARTS),('__CHART_JS__',CHART_JS)]:
        page=page.replace(key,value)
    page=page.replace('<section id=','<section class="structure-section" id=')
    for n in range(1,5):
        page=page.replace('<h2>'+str(n)+'. ','<h2><span class="section-number">0'+str(n)+'</span>')
    page=page.replace('class="card scroll" id="timeline"','class="chart" id="timeline"')
    page=page.replace('class="card scroll"','class="table-wrap"')
    page=page.replace('class="card controls"','class="structure-controls chapter-controls report-sticky-control"')
    return page


def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('&','\\u0026')


def pack_rank(rank):
    # Signatures recur in rank, cycle and layer tables. Intern only the UI copy;
    # the audit JSON/CSV retains complete original signatures at every row.
    signatures=[]
    signature_ids={}
    def pack(value):
        if isinstance(value,list):
            return [pack(v) for v in value]
        if isinstance(value,dict):
            result={k:pack(v) for k,v in value.items() if k!='signature'}
            if 'signature' in value:
                key=json.dumps(value['signature'],ensure_ascii=False,separators=(',',':'))
                if key not in signature_ids:
                    signature_ids[key]=len(signatures)
                    signatures.append(value['signature'])
                result['signature_ref']=signature_ids[key]
            return result
        return value
    ui=pack(dict(rank_id=rank['rank_id'],stats=rank['stats'],layers=rank['layers'],validation=rank['validation'],
                 supplementary_status=rank['supplementary_status'],loaded=True))
    ui['signatures']=signatures
    return ui


DEVICE_CSS=r'''
/* Device layout adaptations; shared report_styles() owns the visual theme. */
.device-report header p{color:#d6e4f2;margin:8px 0 0}
.device-report .report-mode{font-size:12px;color:var(--muted);margin:0 0 14px}
.device-report .report-mode .tag{background:#edf5ff;color:var(--blue)}
.device-report #cards{margin:12px 0}.device-report #cards .unit{font-size:12px;font-weight:400;color:var(--muted);margin-left:5px}
.device-report #timeline{margin:16px 0;padding:12px 0;border:1px solid var(--line);border-radius:8px}
.device-report #timeline svg{min-width:900px}
.device-report #scope{font-size:13px;color:var(--muted)}
.device-report #links{border:0;border-top:1px solid var(--line);border-radius:0;padding:14px 0;font-size:12px}
.device-report #top td:first-child,.device-report #layerTop td:first-child{min-width:240px;max-width:420px}
.device-report #rankTable td:nth-child(n+2),.device-report #communicationTable td:nth-child(n+2){font-variant-numeric:tabular-nums}
.device-report .table-wrap{max-height:620px}.device-report .table-wrap th{top:0;z-index:1}
.device-report #config .table-wrap{max-height:none}.device-report #config td:first-child{width:22%}.device-report #config td:nth-child(2){width:35%}
.device-report #config pre{max-height:420px}
.device-report .operator-signature{margin:6px 0;max-height:360px;overflow:auto;min-width:200px}.device-report .operator-signature dt{font-weight:650;color:var(--muted)}.device-report .operator-signature dd{margin:2px 0 9px;overflow-wrap:anywhere}.device-report .operator-signature code{white-space:pre-wrap}
@media(max-width:650px){.device-report #chapter-toolbar{padding:10px}.device-report #chapter-toolbar nav a{padding:6px 8px;font-size:12px}.device-report .structure-controls label{width:100%}}
'''


TEMPLATE=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NPU 设备执行报告 · DSpark</title><style>
__STYLE__</style></head><body class="device-report">
<header><h1>模型 Profiling 分析报告</h1></header>
<div id="chapter-toolbar" class="toolbar"><nav aria-label="报告章节导航"><a href="#config">01 部署与测试条件</a><a href="#overview">02 整体耗时总览</a><a href="#cycles">03 Rank / 设备执行周期分析</a><a href="#operators">04 模型层与算子分析</a></nav></div><div class="layout"><main>
<section id="config"><h2>1. 部署与测试条件</h2><div class="card scroll"><table><tr><th>项目</th><th>本次值</th><th>说明 / 来源</th></tr>__CONFIG__</table></div><details><summary>完整测试配置与来源</summary><pre>__CONFIG_DETAILS__</pre></details><p>PP、候选 token 数和 Batch 作用范围尚未确认。源码记录包含本地文件哈希，部署源码的 commit 尚未核实。硬件利用率估算、MFU、实测 HBM 带宽、业务吞吐量和投机接受率均保留缺失状态。</p><p><a href="test_conditions.json">测试条件</a> · <a href="report_validation.json">报告验收</a> · <a href="summary.json">摘要</a> · <a href="report_data.json">逐 Rank 分析数据</a></p></section>
<section id="overview"><h2>2. 整体耗时总览</h2>__OVERVIEW_STATS__<details><summary>全采集区间明细（不受上方周期筛选）</summary><p>统计区间从本卡首条活动任务开始，到末条活动任务结束，覆盖全部导出 Stream。设备活动时间按任务执行区间去重计算；设备活动时间与空闲时间（Free）之和等于统计区间时长。各卡的统计区间独立，尚未建立跨卡迭代对应关系。</p>__OVERVIEW_CHARTS__<div class="card scroll" id="rankTable"></div><h3>通信相关任务与计算任务的重叠时间</h3><div class="card scroll" id="communicationTable"></div><div class="card"><h3>任务关联与数据缺失</h3><p>Target 图内辅助任务通过图执行标记和各 Stream 的重复任务序列关联。Draft 特征融合与 context KV 预计算分别列出，归入 Draft 模型执行；输入、位置、slot mapping 和 Attention 元数据归入 Input Prepare。采样、投机校验、结果处理与结果复制归入 Sampling / Verify。图外阶段须匹配完整的算子序列、张量 Shape 及已核验源码；辅助复制须匹配生产者及跨 Stream 的 RECORD/(WAIT)/COPY/RECORD 任务 ID 链。逐周期匹配结果见阶段归属校验附件。</p><p>融合通信算子的耗时包含计算和通信。表中同时统计独立通信任务和融合通信算子。重叠时间表示这些任务与独立计算任务同时执行的时间；关键路径分析还需要任务依赖关系。各 Rank 的补充附件包含 Host 算子、API、PMU、MC2 和解析日志。</p></div></details></section>
<section id="cycles"><h2>3. Rank / 设备执行周期分析</h2><div class="card controls"><label>Rank <select id="rank"></select></label><label>范围 <select id="cycle"></select></label><label>模型 <select id="role"><option value="all">全部模型</option><option value="target">Target</option><option value="draft">Draft</option></select></label></div><p id="scope"></p><div id="cards" class="grid"></div><details class="metric-definitions"><summary>指标定义与统计口径</summary><div class="table-wrap"><table><tr><th>指标</th><th>定义</th></tr>
<tr><td>设备侧执行耗时</td><td>一个执行周期内，已关联活动任务的最晚结束时间减去最早开始时间，包含任务间的空闲间隔。平均值按所选有效周期计算。未关联任务不参与确定起止边界。</td></tr>
<tr><td>Target / Draft forward 执行耗时</td><td>forward（前向执行）：从模型入口算子开始到输出算子结束的时间，本报告以主执行 Stream 的记录确定起止边界。Target 包含最终 RMSNorm，Draft 截止源码 hc_head 对应算子序列的最终 Cast；特征融合、context KV 预计算、辅助任务及 logits 在阶段表中单列，并计入 Draft 模型执行。hc_head 是源码函数名，不是本次 Trace 的事件名。</td></tr>
<tr><td>设备活动时间</td><td>活动任务执行区间的并集时长，重叠部分只计一次。统计包含计算、通信和复制任务，排除控制等待、事件管理及图执行标记。</td></tr>
<tr><td>设备空闲时间（Free）</td><td>统计区间时长减去本卡全部导出活动任务的活动时间，包括未关联任务和其他周期的任务。该指标反映导出任务时间线中的空闲区间。</td></tr>
<tr><td>累计执行时间</td><td>各任务执行时长之和，并发任务分别计时。累计值可能超过统计区间时长。</td></tr>
<tr><td>已关联活动任务占比 / 活动时间占比</td><td>分别计算已关联活动任务数占全部活动任务数的比例，以及已关联任务的活动时间占全部设备活动时间的比例。</td></tr>
<tr><td>阶段平均耗时</td><td>计算、通信等阶段按任务执行区间去重，再对具有有效记录的所选周期求平均；Free 行展示平均空闲时间。不同阶段可能并发，阶段耗时之和可能超过设备侧执行耗时。相邻周期已分类任务若与当前观察区间重叠，其重叠片段按已确认阶段纳入观测统计，原始周期归属保持不变；来源事件及片段边界见 phases.csv。</td></tr>
</table></div></details><div class="card scroll" id="phaseTable"></div>__CYCLE_CHARTS__<div class="card scroll" id="timeline"></div>__STREAM_CHARTS__<div class="card scroll" id="quality"></div><div class="card" id="links"></div></section>
<section id="operators"><h2>4. 模型层与算子分析</h2><p>本节沿用上方的 Rank、执行周期和模型筛选条件。按算子名称及输入输出 Shape（形状）、Dtype（数据类型）、Format（存储格式）分组，并按累计执行时间排序。执行次数按 Kernel 明细记录计数。累计执行时间分别计入并发算子的耗时。</p>__OPERATOR_CHARTS__<div class="card scroll" id="top"></div><div class="card controls"><label>层 <select id="layer"></select></label><span class="muted">选择执行周期和模型层查看明细。未确定所属层的任务仍计入相应模型或本卡统计。</span></div>__LAYER_CHARTS__<div class="card scroll" id="layerTable"></div><div class="card scroll" id="layerTop"></div></section>
<footer><p class="muted">默认均值排除首个执行周期，首周期可单独查看；预热阶段尚未确认。时间线按原始时间戳展示任务、间隙和并发。所有耗时单位为 ms。</p></footer></main></div>
<script id="data" type="application/json">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
function create(tag,text,cls){const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;}
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const statusText=x=>({available:'可用',partial:'部分可用',invalid:'校验失败',not_collected:'未采集',empty:'无记录',unverified:'待核验'})[x]||String(x);
const modelLabel=x=>({target:'Target',draft:'Draft',all:'全部模型'})[x]||x;
const ms=n=>n==null?'未测量':(n/1e6).toFixed(2), pct=(a,b)=>b?(100*a/b).toFixed(2)+'%':'—';
const names={target_forward:'Target forward',target_graph_aux:'Target 图内辅助任务',target_logits:'Target logits 计算',draft_forward:'Draft forward',draft_auxiliary:'Draft 辅助 Stream',draft_logits:'Draft logits 计算',draft_markov:'Draft Markov Head',draft_feature_fusion:'Draft：Target 特征融合',draft_context_kv:'Draft：Context KV 预计算',sampling_output:'采样结果复制',input_prepare:'输入准备',sampling_verify:'采样 / 投机校验',other_activity_in_window:'其他任务活动',free:'设备空闲（Free）'};
const colors={target_forward:'#2563eb',target_graph_aux:'#8cb6ef',target_logits:'#2366c8',draft_forward:'#10a37f',draft_auxiliary:'#70c3ad',draft_logits:'#008978',draft_markov:'#7755bd',draft_feature_fusion:'#68a66b',draft_context_kv:'#25a18e',sampling_output:'#c47791',sampling_verify:'#e45c78',input_prepare:'#8b5cf6',other_activity_in_window:'#94a3b8',free:'#ccd6e2'};
function table(headers,rows){return '<table><thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function options(el,rows,value){el.innerHTML=rows.map(([v,label])=>'<option value="'+esc(v)+'">'+esc(label)+'</option>').join('');if(rows.some(r=>r[0]===value))el.value=value}
options($('rank'),D.ranks.map(r=>[r.rank_id,'Rank '+r.rank_id]));
$('rankTable').innerHTML=table(['Rank','设备执行周期数','统计时长（ms）','设备活动时间（ms）','空闲时间（ms）','已关联活动任务占比','已关联活动时间占比','数据校验'],D.ranks.map(r=>{const s=r.stats;return [esc(r.rank_id),s.cycle_count,ms(s.window_ns),ms(s.active_union_ns),ms(s.free_ns),pct(s.assigned_active_count,s.active_event_count),pct(s.assigned_active_union_ns,s.active_union_ns),r.validation.kernel_match&&r.validation.task_coverage?'通过':'部分数据缺失']}));
$('communicationTable').innerHTML=table(['Rank','通信相关任务数','累计执行时间（ms）','通信相关任务活动时间（ms）','计算重叠时间（ms）','通信量 / 带宽'],D.ranks.map(r=>{const c=r.stats.communication;return [esc(r.rank_id),c.count,ms(c.sum_ns),ms(c.union_ns),ms(c.compute_overlap_ns),'未测量']}));
function rank(){return D.ranks.find(r=>r.rank_id===$('rank').value)}
function selected(){const cs=rank().stats.cycles;return $('cycle').value==='overview'?cs.filter(c=>!c.first):cs.filter(c=>c.cycle_id===$('cycle').value)}
function visible(p){const role=$('role').value;return role==='all'||p.role===role||p.role==='all'}
function phaseLabel(p){return (['sampling_verify','sampling_output','input_prepare'].includes(p.stage)?(p.role==='target'?'Target ':'Draft '):'')+(names[p.stage]||p.stage)}
function signatureDetail(r){const values=r.signature||rank().signatures[r.signature_ref]||[],labels=['输入 Shape','输入 Dtype','输入 Format','输出 Shape','输出 Dtype','输出 Format'];return '<details><summary>输入 / 输出参数</summary><dl class="operator-signature">'+labels.map((label,i)=>'<dt>'+label+'</dt><dd><code>'+esc(values[i]===undefined?'未提供':values[i]===''?'""（导出原值）':values[i])+'</code></dd>').join('')+'</dl></details>'}
function opTable(rows){return table(['算子（Kernel）名称','模型','执行次数','累计执行时间（ms）','平均单次执行耗时（ms）','输入输出参数'],rows.map(r=>[esc(r.name),esc(modelLabel(r.role)),r.count,ms(r.sum_ns),ms(r.sum_ns/r.count),signatureDetail(r)]))}
function refresh(){const r=rank(),cs=selected(),one=cs.length===1,role=$('role').value;
 setupTraceCycle();
 $('scope').textContent='Rank '+r.rank_id+' · '+cs.length+' 个设备执行周期 · '+(one?cs[0].cycle_id:'默认排除首个执行周期；尚未建立跨 Rank 迭代对应关系');
 const mean=(fn)=>{const vs=cs.map(fn).filter(v=>v!=null);return vs.length?vs.reduce((a,b)=>a+b,0)/vs.length:null};
 const cards=[['平均设备侧执行耗时',mean(c=>c.span_ns)],['Target 平均 forward 执行耗时',mean(c=>c.target?.span_ns)],['Draft 平均 forward 执行耗时',mean(c=>c.draft?.span_ns)],['平均设备空闲时间',mean(c=>c.free_ns)]];
 $('cards').innerHTML=cards.map(([label,n],i)=>'<div class="card'+(i===0?' primary':'')+'"><h3>'+esc(label)+'</h3><div class="value">'+ms(n)+'<span class="unit">ms</span></div></div>').join('');
 const phases=[...new Map(cs.flatMap(c=>c.phases).filter(visible).map(p=>[p.stage+':'+p.role,p])).values()];
 $('phaseTable').innerHTML=table(['阶段','平均耗时（ms）','统计口径'],phases.map(p=>[esc(phaseLabel(p)),ms(mean(c=>c.phases.find(q=>q.stage===p.stage&&q.role===p.role)?.activity_ns)),p.stage==='free'?'按本区间全部导出活动任务计算':p.stage==='other_activity_in_window'?'区间内仍未完成阶段归属的活动时间':'按模型结构关联的任务；并发区间去重']));
 if(traceCycle()){const c=traceCycle(),ps=c.phases.filter(visible).sort((a,b)=>{const late=p=>p.stage==='free'?2:p.stage==='other_activity_in_window'?1:0;return late(a)-late(b)||((a.intervals[0]||[Infinity])[0]-(b.intervals[0]||[Infinity])[0])}),width=840,left=220;let svg='<svg viewBox="0 0 1190 '+(ps.length*38+46)+'" role="img" aria-label="所选设备执行周期的阶段时间线">';
 for(let t=0;t<=4;t++){let x=left+width*t/4;svg+='<text x="'+x+'" y="17" font-size="11">'+ms(c.span_ns*t/4)+' ms</text>'}
 ps.forEach((p,i)=>{let y=30+i*38;svg+='<text x="0" y="'+(y+17)+'" font-size="12">'+esc(phaseLabel(p))+'</text><rect x="'+left+'" y="'+y+'" width="'+width+'" height="24" fill="#f2f4f7"/>';
 for(const [a,b] of p.intervals){svg+='<rect x="'+(left+width*a/c.span_ns)+'" y="'+y+'" width="'+(width*(b-a)/c.span_ns)+'" height="24" fill="'+(colors[p.stage]||'#888')+'"><title>'+esc(phaseLabel(p))+': '+ms(b-a)+' ms</title></rect>'}
 svg+='<text x="1070" y="'+(y+17)+'" font-size="11">合计 '+ms(p.activity_ns)+'</text>'});$('timeline').innerHTML=svg+'</svg>';
 }else $('timeline').textContent='选择一个执行周期，查看各阶段的起止时间及并发关系。当前概览展示所选周期的平均值。';
 $('top').innerHTML=opTable(one?cs[0].top_by_role[role]||[]:r.stats.overview_top[role]||[]);
 $('quality').innerHTML=table(['数据校验项','结果 / 统计范围'],[
 ['Kernel 明细与 Trace 事件匹配',r.validation.kernel_match?'通过':'存在未匹配或歧义记录'],['Rank / Device 映射与任务核验',r.validation.task_coverage?'通过（全局 Rank → 本地 Device 映射）':'未通过校验'],
 ['未关联活动任务',r.stats.unassigned_active_count+' 条；累计执行时间 '+ms(r.stats.unassigned_active_duration_ns)+' ms（并发任务分别计时）'],
 ['Host 算子异常行',String(r.supplementary_status.host_operators.invalid_rows)+' 行；已从有效汇总中排除。汇总状态：'+esc(statusText(r.supplementary_status.host_operators.status))],
 ['API 统计 / 导出器 Free 统计',esc(statusText(r.supplementary_status.apis.status))+' / '+esc(statusText(r.supplementary_status.exporter_free.status))+'；范围为本次导出数据'],
 ['端到端请求时延 / 投机接受率 / 吞吐量','未测量'],['跨卡迭代对应关系与时钟','尚未确认；各 Rank 独立统计']]);
 const base='ranks/'+encodeURIComponent(r.rank_id)+'/';
 $('links').innerHTML=[['device_attribution.json','设备周期与任务关联'],['device_events.csv','全部设备任务（含未关联任务）'],['kernels.csv','Kernel 签名与源数据行'],['cycles.csv','逐周期指标'],['phases.csv','阶段区间'],['operators.csv','全部导出算子统计'],['layers.csv','层明细'],['supplementary_data.json','Host / API / Free / 元数据'],['capture_sources.json','数据库、MC2 与日志'],['stage_classification.json','逐周期阶段归属校验'],['validation.json','Rank 数据校验结果']].map(([p,label])=>'<a href="'+base+p+'">'+label+'</a>').join(' · ');
 const ls=one?r.layers.filter(l=>l.cycle_id===cs[0].cycle_id&&(role==='all'||l.role===role)):[];
 options($('layer'),[['all','全部层'],...ls.map(l=>[l.role+':'+l.layer,modelLabel(l.role)+' 层 '+l.layer])]);refreshLayer();
 renderDeviceCharts();
}
function refreshLayer(){const cs=selected();let ls=cs.length===1?rank().layers.filter(l=>l.cycle_id===cs[0].cycle_id&&($('role').value==='all'||l.role===$('role').value)):[];
 if($('layer').value!=='all')ls=ls.filter(l=>l.role+':'+l.layer===$('layer').value);
 $('layerTable').innerHTML=table(['模型','层编号','Kernel 执行次数','累计执行时间（ms）','设备活动时间（ms）'],ls.map(l=>[esc(modelLabel(l.role)),l.layer,l.count,ms(l.sum_ns),ms(l.active_ns)]));
 $('layerTop').innerHTML=ls.length===1?opTable(ls[0].top):'选择执行周期和模型层，查看该层耗时最高的算子。';renderLayerTracing();}
window.registerDeviceRank=(id,data)=>{const i=D.ranks.findIndex(r=>r.rank_id===id);if(i>=0)D.ranks[i]=data};
async function changeRank(){const id=$('rank').value;$('cycle').disabled=true;$('role').disabled=true;
 try{if(!rank().loaded){$('scope').textContent='正在读取 Rank '+id+' 的本地明细…';await new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='ranks/'+encodeURIComponent(id)+'/ui_data.js';s.onload=resolve;s.onerror=()=>reject(Error('无法读取本地 Rank 明细，请保留完整报告目录'));document.body.appendChild(s)})}
 if($('rank').value!==id)return;options($('cycle'),[['overview','默认概览（排除首个执行周期）'],...rank().stats.cycles.map(c=>[c.cycle_id,'执行周期 '+c.ordinal])]);refresh();
 }catch(e){$('scope').textContent=String(e)}finally{if($('rank').value===id){$('cycle').disabled=false;$('role').disabled=false}}}
__STICKY_JS__
__CHART_JS__
__OVERVIEW_STATS_JS__
__SPECULATION_JS__
initializeSpeculation();
initializeOverview();
initializeDeviceCharts();
initializeStickyControls();
$('rank').addEventListener('change',changeRank);$('cycle').addEventListener('change',refresh);$('role').addEventListener('change',refresh);$('layer').addEventListener('change',refreshLayer);changeRank();
</script></body></html>'''
