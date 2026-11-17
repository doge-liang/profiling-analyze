const resourceLabels=['Cube','Vector','AIC MTE2','AIV MTE2'];
const resourceColors=['#2366c8','#009d84','#8b5be2','#d5779f'];
function weightedMainType(result){
 const types=[result.types.HCA,result.types.CSA];
 const count=types.reduce((sum,type)=>sum+type.count,0);
 const mean=values=>values.every(Number.isFinite)?values.reduce((sum,value,index)=>sum+value*types[index].count,0)/count:null;
 const source={},target={};
 for(const key of ['wall','gmm','dispatch','combine'])source[key]=mean(types.map(type=>type.source[key]));
 for(const key of ['gmm','dispatch','combine'])target[key]=mean(types.map(type=>type.target[key]));
 return {source,target,count,wall:mean(types.map(type=>type.wall))};
}

function wholeMainGroup(groups,c,result,parameters){
 const mainGroups=['HCA','CSA'].map(kind=>groups.find(group=>group.kind===kind));
 if(mainGroups.some(group=>!group))return null;
 const totalCount=result.types.HCA.count+result.types.CSA.count;
 const operators=new Map(),stages=new Map();
 for(const group of mainGroups){
  const count=result.types[group.kind].count,weight=count/totalCount;
  const targetRows=operatorRowsFor(group,c,result,'target');
  for(const [index,op] of group.operators.entries()){
   if(!operators.has(op.key)){
    operators.set(op.key,{
     ...op,source_ms:0,target_duration:0,modeled:null,resource_source_ms:0,
     ratios:[null,null,null,null],times_us:[null,null,null,null],
     coverage:Array.from({length:4},()=>({time_calls:0,ratio_calls:0,cycles:0,total_calls:0})),
     ratio_numerators:[0,0,0,0],
    });
   }
   const combined=operators.get(op.key);
   combined.source_ms+=op.source_ms*weight;
   combined.resource_source_ms+=op.source_ms*(group.reference_layer_round_samples??group.stage_detail?.samples??group.reference_samples);
   const targetValue=targetRows[index].duration;
   combined.target_duration=combined.target_duration===null||targetValue===null?null:combined.target_duration+targetValue;
   for(let pipe=0;pipe<4;pipe++){
    const coverage=op.coverage?.[pipe];
    if(coverage){
     for(const field of ['time_calls','ratio_calls','cycles','total_calls'])combined.coverage[pipe][field]+=coverage[field]||0;
     if(Number.isFinite(op.ratios?.[pipe]))combined.ratio_numerators[pipe]+=op.ratios[pipe]*coverage.cycles;
    }
    if(Number.isFinite(op.times_us?.[pipe]))combined.times_us[pipe]=(combined.times_us[pipe]??0)+op.times_us[pipe];
   }
  }
  for(const row of stageRowsFor(group,c,result,parameters)){
   if(!stages.has(row.key))stages.set(row.key,{key:row.key,label:row.label,source_ms:0,target_ms:0});
   const combined=stages.get(row.key);
   combined.source_ms+=row.source*weight;
   combined.target_ms=Number.isFinite(combined.target_ms)&&Number.isFinite(row.target)?combined.target_ms+row.target*weight:null;
  }
 }
 for(const op of operators.values()){
  op.ratios=op.coverage.map((coverage,index)=>coverage.cycles?op.ratio_numerators[index]/coverage.cycles:null);
  delete op.ratio_numerators;
 }
 const order=['attention_hcpre','prepare_qkv','prepare_compress','prepare_indexer','prepare_qkv_compress',
  'prepare_qkv_indexer','prepare_compress_indexer','prepare_qkv_compress_indexer','prepare_other','prepare_uncovered',
  'attention_prepare','attention','attention_output','attention_post','moe_prepare','dispatch','experts','combine','ffn_output','ffn_post'];
 const orderedStages=[...stages.values()].sort((left,right)=>order.indexOf(left.key)-order.indexOf(right.key));
 const preparation=mainGroups.flatMap(group=>(group.stage_detail?.preparation||[]).map(row=>({
  ...row,key:group.kind+'_'+row.key,label:group.kind+' · '+preparationLabel(row),
 })));
 const stage_detail={
  status:mainGroups.every(group=>group.stage_detail?.status==='MATCHED')?'MATCHED':'UNAVAILABLE',
  reason:mainGroups.filter(group=>group.stage_detail?.status!=='MATCHED').map(group=>group.stage_detail?.reason||group.kind+' 缺少细项').join('。'),
  samples:mainGroups.reduce((sum,group)=>sum+(group.stage_detail?.samples||0),0),preparation,
  preparation_partition:mainGroups.every(group=>group.stage_detail?.preparation_partition)?[]:null,
  preparation_note:'Target 主模型全层视图的准备细项按 HCA、CSA 分别展示源实测统计。各行保留所属类别的参考层轮样本、均值及 P50/P90。',
 };
 return {
  kind:'MAIN',role:'main',operators:[...operators.values()],stages:orderedStages,stage_detail,
  reference_layers:mainGroups.flatMap(group=>group.reference_layers),
  reference_samples:mainGroups.reduce((sum,group)=>sum+(group.reference_layer_round_samples??group.stage_detail?.samples??group.reference_samples),0),
  matched:Object.fromEntries(['gmm','dispatch','combine'].map(key=>[key,mainGroups.every(group=>group.matched[key])])),
  resource_reason:mainGroups.map(group=>group.resource_reason||'').filter(Boolean).join('。'),
 };
}
function diagnosticSvg(width,height,body,label,axes){return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${safe(label)}" data-x-title="${safe(axes.x)}" data-y-title="${safe(axes.y)}">${body}</svg>`;}
function horizontalAxes({left,plot,top,bottom,maximum,xTitle,yTitle,percentage=false}){
 let body=`<g class="chart-axes" data-axis-maximum="${maximum}" fill="#52637a"><text x="2" y="${top-12}">纵轴 · ${safe(yTitle)}</text>`;
 for(let index=0;index<=4;index++){
  const x=left+plot*index/4,value=maximum*index/4;
  body+=`<line x1="${x}" x2="${x}" y1="${top}" y2="${bottom}" stroke="#e4eaf2"/><line x1="${x}" x2="${x}" y1="${bottom}" y2="${bottom+4}" stroke="#94a3b8"/><text class="axis-tick" x="${x}" y="${bottom+19}" text-anchor="middle">${axisNumber(value)}${percentage?'%':''}</text>`;
 }
 body+=`<path d="M${left},${top}V${bottom}H${left+plot}" fill="none" stroke="#94a3b8"/><text x="${left+plot/2}" y="${bottom+39}" text-anchor="middle">${safe(xTitle)}</text></g>`;
 return body;
}
function operatorRowsFor(group,c,r,view){
 if(group.kind==='MAIN')return group.operators.map(op=>({...op,duration:view==='target'?op.target_duration:op.source_ms}));
 const target=r.types[group.kind];
 return group.operators.map(op=>{
  let duration=op.source_ms;
  if(view==='target'){
   if(op.modeled){const baseline=target.source[op.modeled],projected=target.target[op.modeled];duration=projected===null?null:baseline>0?duration*projected/baseline:duration;}
   duration=duration===null?null:duration*target.count;
   if(Object.values(target.target).every(value=>value===null))duration=null;
  }
  return {...op,duration};
 });
}
function renderOperatorRanking(host,rows,{xTitle='算子耗时（ms）',timeUnit='ms'}={}){
 const valid=rows.filter(row=>row.duration!==null&&Number.isFinite(row.duration));
 const total=valid.reduce((sum,row)=>sum+row.duration,0);
 const top=[...valid].sort((a,b)=>b.duration-a.duration||a.key.localeCompare(b.key)).slice(0,20);
 if(!top.length){host.innerHTML='<p class="sub">当前范围没有可展示的算子耗时。</p>';return;}
 const width=Math.max(560,host.clientWidth),left=Math.min(245,width*.39),right=120,plot=width-left-right,step=16,topY=32;
 const maximum=Math.max(...top.map(row=>row.duration),.001)*1.06;
 const bottom=topY+top.length*step+2;
 let body=horizontalAxes({left,plot,top:topY,bottom,maximum,xTitle,yTitle:'算子（Top 20）'});
 body+=`<text x="${width-56}" y="${topY-12}" text-anchor="end">耗时</text><text x="${width-3}" y="${topY-12}" text-anchor="end">占比</text>`;
 top.forEach((row,index)=>{
  const y=topY+index*step,share=total>0?row.duration/total:0;
  body+=`<g><title>${safe(row.name)}\n${safe(JSON.stringify(row.signature))}\n耗时 ${n(row.duration)} ${timeUnit}\n占比 ${(share*100).toFixed(2)}%</title><text x="2" y="${y+10}">${safe(row.name.length>32?row.name.slice(0,30)+'…':row.name)}</text><rect x="${left}" y="${y}" width="${row.duration/maximum*plot}" height="12" fill="#245bce" rx="2"/><text data-value="operator-duration" x="${width-56}" y="${y+10}" text-anchor="end">${n(row.duration)}</text><text data-value="operator-share" x="${width-3}" y="${y+10}" text-anchor="end">${(share*100).toFixed(1)}%</text></g>`;
 });
 body+=`<text x="${left}" y="${bottom+60}" fill="#617188">占比分母为已知算子累计耗时 ${n(total)} ${timeUnit}</text>`;
 host.innerHTML=diagnosticSvg(width,bottom+72,body,'Top 20 算子耗时与占比',{x:xTitle,y:'算子（Top 20）'});
}
function stageRowsFor(group,c,r,parameters){
 if(group.kind==='MAIN')return group.stages.map(stage=>({key:stage.key,label:stage.label,source:stage.source_ms,target:stage.target_ms}));
 const target=r.types[group.kind];
 const invalidTarget=Object.values(target.target).every(value=>value===null);
 const topk=group.kind==='SWA'?parameters.dk:parameters.k;
 const computeChange=target.source.gmm===null?
  (parameters.gmmMethod==='measured'||topk===c.params.source_k?0:NaN):target.target.gmm-target.source.gmm;
 return group.stages.map(stage=>({key:stage.key,label:stage.label,source:stage.source_ms,
  target:invalidTarget?NaN:stage.source_ms+(['dispatch','combine'].includes(stage.key)?(target.target[stage.key]===null?NaN:target.target[stage.key]-target.source[stage.key]):stage.key==='experts'?computeChange:0)}));
}
function renderStageBreakdown(group,c,r,parameters){
 const target=r.types[group.kind],whole=group.kind==='MAIN',scale=whole?target.count:1;
 const stages=stageRowsFor(group,c,r,parameters).map(row=>({...row,source:row.source*scale,target:Number.isFinite(row.target)?row.target*scale:NaN}));
 const xTitle=whole?'Target 主模型全层阶段累计耗时（ms）':'平均每层阶段耗时（ms/层）';
 const host=$('stageBreakdown'),width=Math.max(560,host.clientWidth),left=Math.min(230,width*.39),right=100,plot=width-left-right,step=29,top=36;
 const maximum=Math.max(.001,...stages.flatMap(row=>[row.source,row.target]).filter(Number.isFinite))*1.05;
 const bottom=top+stages.length*step;
 let body=horizontalAxes({left,plot,top,bottom,maximum,xTitle,yTitle:'阶段'});
 body+=`<text x="${left}" y="12" fill="#617188">${whole?'源参考按目标层数累计':'源实测参考'}（蓝） / 目标估计（橙）</text>`;
 stages.forEach((row,index)=>{const y=top+index*step;body+=`<text x="2" y="${y+15}">${safe(row.label)}</text>`;
  [row.source,row.target].forEach((value,series)=>{if(Number.isFinite(value))body+=`<rect x="${left}" y="${y+series*10}" width="${value/maximum*plot}" height="8" fill="${series?'#ce9145':'#245bce'}"><title>${safe(row.label)} · ${series?'目标估计':'源实测参考'} ${n(value)} ms/层</title></rect>`;});
  body+=`<text x="${width-3}" y="${y+15}" text-anchor="end">${n(row.source)} / ${n(row.target)}</text>`;
 });
 host.innerHTML=diagnosticSvg(width,bottom+53,body,'实测与外推的拆阶段耗时柱形图',{x:xTitle,y:'阶段'});
 $('stageScopeNote').textContent=whole?`Target 主模型 ${target.count} 层的层内阶段累计。源参考按相同目标层数组合累计 ${n(stages.reduce((sum,row)=>sum+row.source,0))} ms，目标累计 ${n(target.wall===null?null:target.wall*scale)} ms。层间衔接、草稿阶段与轮次剩余区间在完整周期图中展示。`:`${group.kind} 单层平均区间分解。源阶段合计 ${n(stages.reduce((sum,row)=>sum+row.source,0))} ms/层。`+(r.available?`目标阶段合计 ${n(target.wall)} ms/层。阶段已计入层区间。`:`目标阶段合计不可用。${r.reason}`);
 if(group.stage_detail?.preparation_partition){
  $('stageScopeNote').textContent+='准备段按同一时刻已确认的 QKV、Compress、LightningIndexer 分支组合划分，并行时段单列。其他任务可与这些分支同段执行。';
 }
 renderPreparationBreakdown(group,c,stages);
}
function preparationLabel(row){
 const labels={attention_compress:'Compress · KV 压缩与缓存写入',indexer_query:'LightningIndexer · Query 投影 / RoPE',indexer_key_cache:'LightningIndexer · Key / 缓存 / 融合量化',indexer_select:'LightningIndexer · 权重 / 量化 / TopK'};
 if(labels[row.key])return labels[row.key];
 const prefixes={q_low_rank:'QKV · ',q_expand:'QKV · ',q_final:'QKV · ',window_kv_projection:'QKV · ',window_kv_norm:'QKV · ',window_kv_rope:'QKV · ',window_kv_cache:'QKV · ',attention_compress:'Compress · ',indexer_query:'LightningIndexer · ',indexer_key_cache:'LightningIndexer · ',indexer_select:'LightningIndexer · '};
 return (prefixes[row.key]||'')+row.label;
}
function renderPreparationBreakdown(group,c,stages){
 const detail=group.stage_detail,host=$('prepareBreakdown');
 const header=['case','rank','层类别','统计范围','阶段','状态','已确认样本','参考层轮样本',group.kind==='MAIN'?'源参考按目标层数累计ms':'源均值ms/层',group.kind==='MAIN'?'目标全层累计ms':'目标均值ms/层','调用次数均值','kernel累计ms/层','组内并集ms/层','跨度ms/层','并集P50ms','并集P90ms','归属依据'];
 const records=stages.map(row=>[c.id,c.rank,group.kind,'连续互斥阶段',row.label,'MEASURED','','',row.source,Number.isFinite(row.target)?row.target:null]);
 $('exportStages').onclick=()=>csv('阶段与准备细项.csv',[header,...records,...(detail?.preparation||[]).map(row=>[c.id,c.rank,group.kind,'源准备业务组',preparationLabel(row),row.status,row.known_samples,row.total_samples,null,null,row.kernel_count_mean,row.kernel_sum_ms,row.busy_union_ms,row.span_ms,row.p50_busy_ms,row.p90_busy_ms,row.function_entries.join('\n')+'\n'+row.reason])]);
 if(detail?.status!=='MATCHED'){
  $('prepareScopeNote').textContent=detail?.reason||'当前报告缺少细项证据。';host.innerHTML='';$('prepareDetails').innerHTML='';return;
 }
 $('prepareScopeNote').textContent=detail.preparation_note||`参考层×保留周期共 ${detail.samples} 个样本。准备窗为 Attention HCPre 开始至 Attention 本体开始，平均 ${n(detail.preparation_wall_ms)} ms，记录覆盖并集 ${n(detail.preparation_busy_ms)} ms，无记录覆盖区间 ${n(detail.preparation_uncovered_ms)} ms。各业务组可跨流重叠，累计、并集和跨度分别统计。未知项显示 —，结构不适用项标注不适用。目标模型沿用这些准备阶段的源值。`;
 const rows=detail.preparation.filter(row=>row.status!=='NOT_APPLICABLE');
 const width=Math.max(700,host.clientWidth),left=Math.min(330,width*.43),right=125,plot=width-left-right,top=36,step=29,bottom=top+rows.length*step;
 const maximum=Math.max(.001,...rows.flatMap(row=>[row.kernel_sum_ms,row.busy_union_ms]).filter(Number.isFinite))*1.05;
 let body=horizontalAxes({left,plot,top,bottom,maximum,xTitle:'平均每层准备细项耗时（ms/层）',yTitle:'业务组'});
 body+=`<text x="${left}" y="12" fill="#617188">kernel 累计（蓝） / 组内时间并集（橙）</text>`;
 rows.forEach((row,index)=>{const y=top+index*step,label=preparationLabel(row);
  body+=`<text x="2" y="${y+15}">${safe(label)}</text>`;
  [row.kernel_sum_ms,row.busy_union_ms].forEach((value,series)=>{if(Number.isFinite(value))body+=`<rect x="${left}" y="${y+series*10}" width="${value/maximum*plot}" height="8" fill="${series?'#ce9145':'#245bce'}"><title>${safe(label)} ${n(value)} ms/层</title></rect>`;});
  body+=`<text x="${width-3}" y="${y+15}" text-anchor="end">${n(row.kernel_sum_ms)} / ${n(row.busy_union_ms)}</text>`;
 });
 host.innerHTML=diagnosticSvg(width,bottom+53,body,'Attention 准备业务细项源实测',{x:'平均每层准备细项耗时（ms/层）',y:'业务组'});
 $('prepareDetails').innerHTML='<table><thead><tr><th>准备细项</th><th>状态 / 已确认样本</th><th>平均调用数</th><th>累计 ms/层</th><th>并集 ms/层</th><th>跨度 ms/层</th><th>并集 P50 ms</th><th>并集 P90 ms</th></tr></thead><tbody>'+detail.preparation.map(row=>'<tr><td><details><summary>'+safe(preparationLabel(row))+'</summary>'+safe(row.function_entries.join('\n'))+'<p>'+safe(row.reason)+'</p></details></td><td>'+({MATCHED:'已确认',UNKNOWN:'未知',NOT_APPLICABLE:'不适用'}[row.status]||row.status)+' '+row.known_samples+'/'+row.total_samples+'</td>'+[row.kernel_count_mean,row.kernel_sum_ms,row.busy_union_ms,row.span_ms,row.p50_busy_ms,row.p90_busy_ms].map(value=>'<td>'+n(value)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function renderResourceViews(group){
 const source=[...group.operators].sort((a,b)=>(b.resource_source_ms??b.source_ms)-(a.resource_source_ms??a.source_ms));
 const heat=source.slice(0,12);
 $('operatorHeatmap').innerHTML='<table class="heatmap"><caption>资源流水线（列）　纵轴 · 算子（实测耗时 Top 12）</caption><thead><tr><th>算子 / 资源流水线</th>'+resourceLabels.map(label=>`<th>${label}</th>`).join('')+'</tr></thead><tbody>'+heat.map(row=>'<tr><td title="'+safe(row.name)+'">'+safe(row.name.slice(0,40))+'</td>'+resourceLabels.map((_,index)=>{const value=row.ratios?.[index];return value===null||value===undefined?'<td>—</td>':`<td data-measured-ratio="${value}" style="background:rgba(35,102,200,${.04+Math.min(1,value)*.34})" title="实测周期加权活动占比">${(value*100).toFixed(2)}%</td>`;}).join('')+'</tr>').join('')+'</tbody></table><div class="heatmap-scale"><span>实测活动占比</span><span>0%</span><i></i><span>100%</span></div>';
 const dimension=Number($('resourceDimension').value);
 const totals=resourceLabels.map((_,index)=>source.reduce((sum,row)=>sum+(row.times_us?.[index]??0),0));
 const selected=source.filter(row=>row.times_us?.[dimension]!==null&&row.times_us?.[dimension]!==undefined).sort((a,b)=>b.times_us[dimension]-a.times_us[dimension]).slice(0,12);
 const host=$('operatorContribution'),width=Math.max(560,host.clientWidth),left=Math.min(245,width*.39),right=65,plot=width-left-right,step=36,barHeight=6,barStep=8;
 if(!selected.length||!totals[dimension]){host.innerHTML='<p class="sub">当前流水线缺少有效资源时间分母。</p>';return;}
 const top=36,bottom=top+selected.length*step;
 const maxPercent=Math.max(...selected.flatMap(row=>resourceLabels.map((_,field)=>totals[field]>0?(row.times_us?.[field]??0)/totals[field]*100:0)));
 const axisStep=10**Math.floor(Math.log10(maxPercent))/4;
 const axisMaximum=Math.min(100,Math.ceil(maxPercent*1.08/axisStep)*axisStep);
 let body=horizontalAxes({left,plot,top,bottom,maximum:axisMaximum,xTitle:'资源时间贡献（%）',yTitle:'算子（实测 Top 12）',percentage:true});
 body+=`<text x="${left}" y="13" fill="#617188">按实测 ${resourceLabels[dimension]} 贡献排序</text>`;
 selected.forEach((row,index)=>{const y=top+index*step;body+=`<text x="2" y="${y+19}">${safe(row.name.slice(0,32))}</text>`;
  resourceLabels.forEach((label,field)=>{const value=row.times_us?.[field];if(value!==null&&value!==undefined&&totals[field]>0){const share=value/totals[field];body+=`<rect x="${left}" y="${y+field*barStep}" width="${share*100/axisMaximum*plot}" height="${barHeight}" fill="${resourceColors[field]}" opacity="${field===dimension?1:.6}"><title>实测 ${label} ${n(value)} μs · ${ (share*100).toFixed(2)}%</title></rect>`;}});
  body+=`<text x="${width-3}" y="${y+19}" text-anchor="end">${(row.times_us[dimension]/totals[dimension]*100).toFixed(1)}%</text>`;
 });
 host.innerHTML=diagnosticSvg(width,bottom+53,body,'实测算子资源贡献图',{x:'资源时间贡献（%）',y:'算子（实测 Top 12）'});
}
function renderOperatorDiagnostics(){
 const c=currentCase('operatorBaseline');if(!c)return;
 const evidence=DATA.operators?.[c.id],kind=$('operatorKind').value;
 const parameters=scopedInputs('operator'),computed=estimate(c,parameters);
 const r=kind==='MAIN'?{...computed,types:{...computed.types,MAIN:weightedMainType(computed)}}:computed;
 const group=kind==='MAIN'?wholeMainGroup(evidence?.groups||[],c,computed,parameters):evidence?.groups.find(item=>item.kind===kind);
 if(!group){for(const id of ['operatorTop20','stageBreakdown','operatorHeatmap','operatorContribution'])$(id).innerHTML='<p class="sub">当前参考层缺少算子阶段证据。</p>';return;}
 const view=$('operatorView').value;
 $('operatorView').options[0].textContent=kind==='MAIN'?'Target 主模型全层累计估计（ms）':'目标同类层累计估计（ms）';
 $('operatorView').options[1].textContent=kind==='MAIN'?'源参考按目标结构加权均值（ms/层）':'实测参考层平均耗时（ms/参考层）';
 const rows=operatorRowsFor(group,c,r,view);
 const layerCount=r.types[kind].count;
 $('operatorViewNote').textContent=view==='target'?`当前展示${group.role==='draft'?'草稿':'主模型'} ${kind} 的 ${layerCount} 个目标层累计估计。`:`当前展示 ${kind} 参考层 ${group.reference_layers.join(', ')} 的平均每层耗时。`;
 if(kind==='MAIN'){
  $('operatorViewNote').textContent=`Target 主模型全层由 HCA ${computed.types.HCA.count} 层与 CSA ${computed.types.CSA.count} 层组成。${view==='target'?'当前 Top 20 展示两类层的算子累计估计。':'当前 Top 20 展示源参考按目标层数组合加权的单层均值。'}阶段图展示目标 ${layerCount} 层的层内阶段累计。`;
  $('operatorViewNote').append(equationNode(String.raw`T_{\mathrm{main}}=${computed.types.HCA.count}\,\bar t_{\mathrm{HCA}}+${computed.types.CSA.count}\,\bar t_{\mathrm{CSA}}`,true));
 }
 $('operatorScopeNote').textContent=`${c.id} · ${c.rank} · ${kind==='MAIN'?'Target 主模型全层':kind}`+(r.available?'':' · 部分估算不可用');
 $('operatorResourceNote').textContent=`实测参考层 ${group.reference_layers.join(', ')}。资源热力图与贡献图固定使用这些参考层的实测 PMU。${group.resource_reason||''} 未能分摊至完整签名的建模项 ${Object.keys(group.matched).filter(key=>!group.matched[key]).join(', ')||'无'}。`;
 if(kind==='MAIN')$('operatorResourceNote').textContent=`同一 Rank 的 HCA、CSA 源参考层汇总。资源时间累计实测原值，活动占比按实测核周期加权。源参考层 ${group.reference_layers.join(', ')}，共 ${group.reference_samples} 个参考层轮样本。${group.resource_reason||''}`;
 const xTitle=kind==='MAIN'?(view==='source'?'源参考按目标结构加权均值（ms/层）':'Target 主模型全层算子累计耗时（ms）'):(view==='source'?'实测平均耗时（ms/参考层）':'目标同类层累计耗时（ms）');
 renderOperatorRanking($('operatorTop20'),rows,{xTitle,timeUnit:view==='source'?(kind==='MAIN'?'ms/层':'ms/参考层'):'ms'});renderStageBreakdown(group,c,r,parameters);renderResourceViews(group);
 $('operatorDetails').innerHTML='<table><thead><tr><th>算子 / 归档签名</th><th>源参考 ms/层</th><th>当前视图 ms</th>'+resourceLabels.map(label=>`<th>实测 ${label}</th>`).join('')+'</tr></thead><tbody>'+rows.map(row=>`<tr><td>${safe(row.name)}<details><summary>签名</summary>${safe(JSON.stringify(row.signature))}</details></td><td>${n(row.source_ms)}</td><td>${n(row.duration)}</td>`+resourceLabels.map((_,index)=>`<td>${row.ratios?.[index]==null?'—':(row.ratios[index]*100).toFixed(2)+'%'}${row.coverage?.[index]?'<small> · '+row.coverage[index].ratio_calls+'/'+row.coverage[index].total_calls+' 次</small>':''}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
 const costLabel=kind==='MAIN'?(view==='source'?'源参考按目标结构加权均值ms/层':'Target主模型全层累计估计ms'):(view==='source'?'实测参考层平均耗时ms/参考层':'目标同类层累计估计ms');
 $('exportOperators').onclick=()=>csv('算子与实测资源.csv',[['case','rank','层类别','视图','算子','签名',costLabel,...resourceLabels.map(label=>'实测活动占比 '+label),...resourceLabels.map(label=>'实测资源时间μs '+label)],...rows.map(row=>[c.id,c.rank,kind,view,row.name,JSON.stringify(row.signature),row.duration,...(row.ratios||[null,null,null,null]),...(row.times_us||[null,null,null,null])])]);
}
