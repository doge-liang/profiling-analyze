function currentCase(){return DATA.cases.find(c=>c.id===$('baseline').value);}
function inputs(){return {k:Number($('topk').value),dk:Number($('draftTopk').value),nodes:Number($('nodes').value),depth:Number($('depth').value),hca:Number($('hca').value),extra:Number($('overhead').value)/1000,targetDp:Number($('targetDp').value),targetCards:Number($('targetCards').value),gmmMethod:$('gmmMethod').value,dcMethod:$('dcMethod').value};}
function targetEp(c,p){return p.nodes===Math.max(1,Math.ceil(c.params.target_ep/c.params.ranks_per_node))?c.params.target_ep:p.nodes*c.params.ranks_per_node;}
function referenceTime(values,ep){
 const known=[32,64,128].indexOf(ep);if(known>=0)return values[known];
 const mean=(values[0]+values[1]+values[2])/3;
 return mean+(values[2]-values[0])/2*(Math.log2(ep)-6);
}
function estimate(c,p){
 const m=c.methods[0],parameters=c.params,ep=targetEp(c,p);
 const counts={HCA:p.hca,CSA:p.depth-p.hca,SWA:parameters.draft_layers};
 const types={},totals={gmm:0,dispatch:0,combine:0},mainTotals={gmm:0,dispatch:0,combine:0},draftTotals={gmm:0,dispatch:0,combine:0};
 const sourceParts=[m.source_main_wall,m.main_gap,m.source_draft_wall,m.draft_gap,m.residual];
 let reason='',remote=null,invalidCommunication=false;
 if(ep<parameters.source_ep)reason='目标 EP 小于源 EP，超出归档解析器的扩展范围。';
 if(p.hca<parameters.source_counts.HCA||p.depth-p.hca<parameters.source_counts.CSA)reason='目标层类别数量须保留源主模型的类别前缀。';
 if(ep>p.targetCards*parameters.target_chips||p.targetDp>p.targetCards*parameters.target_chips)reason='目标 EP / DP 超出物理卡数与每卡参与芯片数的逻辑 NPU 预算。';
 const experts=parameters.source_experts/parameters.source_ep*ep;
 if(p.k>experts||p.dk>experts)reason='目标 TopK 超过当前 EP 组按固定本地专家数推算的专家总数。';
 let invalidStructure=!!reason;
 if(p.dcMethod==='method1'){
  if(parameters.traffic_scope==='intranode'){
   if(ep!==parameters.source_ep)reason='节点内源样本无法建立跨节点 EP 扩展的通信倍率。';else remote=1;
  }else{
   const local=parameters.traffic_scope==='interhost'?parameters.ranks_per_node:1;
   if(parameters.source_ep<=local)reason='源远端份额为零，当前样本缺少跨组扩展参考。';
   else remote=(1-local/ep)/(1-local/parameters.source_ep);
  }
 }
 let historical=null;
 if(p.dcMethod==='method2'){
  historical=DATA.communication_reference.find(row=>Number(row.bs)===c.bs);
  if(parameters.source_ep!==16||ep!==128)reason='方法二的历史参考转移支持 EP16→EP128。';
  if(!historical)reason='缺少匹配每 DP Batch 的历史通信参考。';
 }
 if(reason&&!invalidStructure)invalidCommunication=true;
 let mainWall=0,draftWall=0;
 for(const [kind,t]of Object.entries(m.types)){
  const k=(kind==='SWA'?p.dk:p.k)/parameters.source_k;
  const target={gmm:t.gmm===null?null:t.gmm*(p.gmmMethod==='topk'?k:1),dispatch:t.dispatch,combine:t.combine};
  if(t.gmm===null&&p.gmmMethod==='topk'&&k!==1)reason='缺少路由 GMM 实测参考，TopK 变化的计算增量不可用。';
  if(p.dcMethod==='method1'&&remote!==null){target.dispatch=t.dispatch*k*remote+p.extra;target.combine=t.combine*k*remote+p.extra;}
  if(p.dcMethod==='method2'&&historical){
   for(const [op,suffix]of [['dispatch','send'],['combine','return']]){
    const values=[32,64,128].map(size=>Number(historical['ep'+size+'_'+suffix]));
    const denominator=referenceTime(values,16);
    if(values.some(v=>!Number.isFinite(v)||v<=0)||!Number.isFinite(denominator)||denominator<=0){reason='历史通信表或 EP16 拟合值无效。';invalidCommunication=true;}
    else target[op]=t[op]*k*values[2]/denominator;
   }
  }
  const computeDelta=t.gmm===null?0:target.gmm-t.gmm;
  const change=computeDelta+target.dispatch-t.dispatch+target.combine-t.combine;
  const wall=t.wall+change;
  if(!Number.isFinite(wall)||wall<=0){reason='目标层区间无有效正值。';invalidStructure=true;}
  types[kind]={source:t,target,change,wall,count:counts[kind]};
  if(kind==='SWA')draftWall+=wall*counts[kind];else mainWall+=wall*counts[kind];
  for(const op of Object.keys(totals)){
   const group=kind==='SWA'?draftTotals:mainTotals;
   if(target[op]===null){totals[op]=null;group[op]=null;}
   else{if(totals[op]!==null)totals[op]+=target[op]*counts[kind];if(group[op]!==null)group[op]+=target[op]*counts[kind];}
  }
 }
 const mainGap=m.main_gap+(p.depth-parameters.source_layers)*m.reference_gap;
 const full=mainWall+mainGap+draftWall+m.draft_gap+m.residual;
 if(!Number.isFinite(full)||full<=0){reason='目标周期超出有效的有限正值范围。';invalidStructure=true;}
 if(reason){
  for(const t of Object.values(types))for(const op of Object.keys(t.target))if(invalidStructure||(invalidCommunication&&op!=='gmm'))t.target[op]=null;
  for(const op of Object.keys(totals)){
   const sum=rows=>rows.some(t=>t.target[op]===null)?null:rows.reduce((value,t)=>value+t.target[op]*t.count,0);
   totals[op]=sum(Object.values(types));mainTotals[op]=sum(Object.entries(types).filter(([kind])=>kind!=='SWA').map(([,t])=>t));draftTotals[op]=sum([types.SWA]);
  }
  return {available:false,reason,types,totals,mainTotals,draftTotals,full:null,base:m.source_cycle,parts:sourceParts.map(()=>null),sourceParts};
 }
 return {available:true,reason:'',types,totals,mainTotals,draftTotals,full,base:m.source_cycle,parts:[mainWall,mainGap,draftWall,m.draft_gap,m.residual],sourceParts};
}
function metricValue(r,c,metric){
 if(['gmm','dispatch','combine'].includes(metric))return r.totals[metric];
 if(r.full===null)return null;
 if(metric==='tpot')return r.full/c.neff;
 if(metric==='throughput')return c.bs*inputs().targetDp*c.neff*1000/(r.full*inputs().targetCards);
 return metric==='full'?r.full:r.totals[metric];
}
function percentChange(target,source){return target===null||source===null||source===0?null:(target/source-1)*100;}
function layerOperatorComparisons(c,r){
 return Object.entries(r.types).flatMap(([kind,type])=>['gmm','dispatch','combine'].map(key=>({
  case:c.id,rank:c.rank,kind,role:kind==='SWA'?'草稿 SWA':'主模型 '+kind,
  operator:{gmm:'GroupMatMul',dispatch:'Dispatch',combine:'Combine'}[key],
  source:type.source[key],target:type.target[key],
  increase:type.target[key]===null||type.source[key]===null?null:type.target[key]-type.source[key],
  percent:percentChange(type.target[key],type.source[key])
 })));
}
function layerComparisonCells(row){
 return `<td>${safe(row.role)}</td><td>${row.operator}</td><td>${n(row.source)}</td><td>${n(row.target)}</td><td>${n(row.increase)}</td><td>${delta(row.percent)}</td>`;
}
let estimates=[];
function renderEstimates(){
 if(!DATA.cases.length){$('estimateContent').hidden=true;$('error').hidden=false;$('error').textContent='当前解析结果缺少可用于此交互适配器的完整 HCA / CSA / SWA 参考。全部来源记录可在下方主题分析中查看。';return;}
 const p=inputs(),c=currentCase();
 $('overhead').disabled=p.dcMethod!=='method1';
 const required=['topk','draftTopk','nodes','depth','hca','targetDp','targetCards'];
 const invalid=required.some(id=>$(id).value===''||!Number.isSafeInteger(Number($(id).value)))||p.k<1||p.dk<1||p.nodes<1||p.depth<c.params.source_layers||p.hca<0||p.hca>p.depth||p.targetDp<1||p.targetCards<1||(p.dcMethod==='method1'&&($('overhead').value===''||!Number.isFinite(p.extra)||p.extra<0));
 $('error').hidden=!invalid;$('error').textContent=invalid?'请填写有效的正整数配置，HCA 数量须介于 0 和目标主层数之间。':'';
 $('estimateContent').hidden=invalid;$('operatorDiagnostics').hidden=invalid;$('trendDashboard').hidden=invalid;if(invalid)return;
 estimates=DATA.cases.map(c=>({c,r:estimate(c,p)}));const r=estimate(c,p);
 $('baselineDescription').textContent=`源 EP=${c.params.source_ep}，源 TopK=${c.params.source_k}，每节点参与 Rank=${c.params.ranks_per_node}，通信范围 ${c.params.traffic_scope}。目标 EP=${targetEp(c,p)}，DP=${p.targetDp}，物理卡=${p.targetCards}，每卡参与逻辑 NPU=${c.params.target_chips}。`;
 $('methodDescription').textContent=`GroupMatMul ${p.gmmMethod==='topk'?'按 TopK 比例外推':'沿用实测'}，Dispatch / Combine ${dcNames[p.dcMethod]}。`+(r.available?'':r.reason);
 $('kBase').textContent=n(r.base)+' ms';$('kRank').textContent=c.id+' · '+c.rank;
 $('kFull').textContent=n(r.full)+(r.full===null?'':' ms');$('kDepth').textContent=p.depth+' 主层 + '+c.params.draft_layers+' 草稿层';
 $('operatorRows').innerHTML=layerOperatorComparisons(c,r).map(row=>'<tr>'+layerComparisonCells(row)+'</tr>').join('');
 const parts=['主层区间','主层衔接','草稿层区间','草稿衔接','剩余 U'];
 chart('composition',[{label:'源实测',points:parts.map((x,i)=>({x,y:r.sourceParts[i]}))},{label:'目标估计',points:parts.map((x,i)=>({x,y:r.parts[i]}))}],{bars:true,xTitle:'周期组成项',yTitle:'耗时（ms）'});legend('compositionLegend',['源实测','目标估计']);
 chart('operatorsChart',[{label:'主模型',points:Object.entries(r.mainTotals).map(([x,y])=>({x,y}))},{label:'草稿',points:Object.entries(r.draftTotals).map(([x,y])=>({x,y}))}],{bars:true,xTitle:'算子类别',yTitle:'目标累计耗时（ms）'});legend('operatorsLegend',['主模型','草稿']);
 const variants=['method1','method2','measured'];
 $('scenarioRows').innerHTML=variants.flatMap(method=>layerOperatorComparisons(c,estimate(c,{...p,dcMethod:method})).map(row=>`<tr><td>${dcNames[method]}</td>${layerComparisonCells(row)}</tr>`)).join('');
 const sweep=[...new Set([c.params.source_k,p.k,p.dk,8,16,24,32,48,64])].filter(k=>k<=c.params.source_experts/c.params.source_ep*targetEp(c,p)).sort((a,b)=>a-b);
 const gmmSeries=Object.entries(c.methods[0].types).map(([kind,type],index)=>({kind,color:colors[index],points:sweep.map(k=>({x:k,y:type.gmm===null?null:type.gmm*(p.gmmMethod==='topk'?k/c.params.source_k:1)}))}));
 const gmmMaximum=Math.max(0,...gmmSeries.flatMap(series=>series.points.map(point=>point.y)).filter(Number.isFinite));
 for(const series of gmmSeries)chart('gmmSensitivity-'+series.kind,[{label:series.kind,color:series.color,points:series.points}],{unit:'ms/层',xTitle:'TopK（激活专家数）',yTitle:'平均每层耗时（ms/层）',yMaximum:gmmMaximum>0?gmmMaximum*1.15:1,precision:6});
 $('gmmSensitivityValues').innerHTML='<table><thead><tr><th>TopK</th>'+gmmSeries.map(series=>`<th>${series.kind}（ms/层）</th>`).join('')+'</tr></thead><tbody>'+sweep.map((k,index)=>'<tr><td>'+k+'</td>'+gmmSeries.map(series=>'<td>'+(series.points[index].y===null?'—':series.points[index].y.toFixed(6))+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
 chart('scenarioChart',variants.map(method=>({label:dcNames[method],points:sweep.map(k=>({x:k,y:estimate(c,{...p,k,dcMethod:method}).full}))})),{xTitle:'主模型 TopK',yTitle:'目标全层周期（ms/周期）'});legend('scenarioLegend',variants.map(m=>dcNames[m]));
 renderTrendPanels(p);
 $('gmmFixedNote').textContent=`固定 ${c.id}、节点=${p.nodes}、层数=${p.depth}。各角色独立扫描 TopK，三图共用相同坐标范围，数值表与悬浮提示显示六位小数。`;
 $('scenarioFixedNote').textContent=`固定 ${c.id}、草稿 TopK=${p.dk}、节点=${p.nodes}、主层数=${p.depth}，横轴为主模型 TopK。`;
 renderOperatorDiagnostics();
 $('durationRows').innerHTML=estimates.map(({c,r})=>`<tr><td>${safe(c.id)}</td><td>${safe(c.rank)}</td><td>${c.params.source_layers}+${c.params.draft_layers}</td><td>${n(r.base)}</td><td>${p.depth}+${c.params.draft_layers}</td><td>${n(r.full)}</td><td>${n(metricValue(r,c,'tpot'))}</td><td>${n(metricValue(r,c,'throughput'))}</td></tr>`).join('');
 $('caseRows').innerHTML=estimates.flatMap(({c,r})=>layerOperatorComparisons(c,r).map(row=>`<tr><td>${safe(c.id)}</td><td>${safe(c.rank)}</td>${layerComparisonCells(row)}</tr>`)).join('');
}
function profilingRows(){return DATA.batch.cases.filter(c=>$('api').value==='all'||String(c.api_server_count)===$('api').value).sort((a,b)=>a.batch_per_dp-b.batch_per_dp||a.speculative_candidates-b.speculative_candidates);}
function renderProfiling(){
 const rows=profilingRows(),metric=$('metric').value;
 const cohorts=new Set(rows.map(c=>c.comparison_group));
 const group=c=>'S='+c.speculative_candidates+(c.api_server_count===null?'':' / API='+c.api_server_count)+(cohorts.size>1?' / 条件组'+c.comparison_group:'');
 const groups=[...new Set(rows.map(group))];
 const series=groups.map(label=>({label,points:rows.filter(c=>group(c)===label).map(c=>({x:c.batch_per_dp,y:c[metric]}))}));
 const duplicates=series.some(s=>new Set(s.points.map(p=>p.x)).size!==s.points.length);
 chart('profilingChart',series,{xTitle:'每 DP Batch',yTitle:$('metric').selectedOptions[0].textContent+'（ms）'});legend('profilingLegend',groups);
 $('metricScope').textContent='横轴为每 DP Batch。各点来自按配置裁剪后保留的本地 HC 周期；主/草稿指标为 HC 层链跨度。不同源条件分组。'+(duplicates?'重复横坐标使用独立观测点展示。':'');
 $('profilingRows').innerHTML=rows.map(c=>`<tr><td>${safe(c.case)}</td><td>${c.batch_per_dp}</td><td>${c.speculative_candidates}</td><td>${c.api_server_count??'未声明'}</td><td>${c.complete_local_cycles}</td><td>${n(c[metric])}</td><td>${n(c.mean_main_chain_ms)}</td><td>${n(c.mean_draft_chain_ms)}</td><td>${safe(c.comparison_scope)}</td></tr>`).join('');
}
function csv(name,rows){const text='\ufeff'+rows.map(row=>row.map(value=>'"'+String(value??'').replaceAll('"','""')+'"').join(',')).join('\r\n');const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);}
function configureCase(){
 const c=currentCase();if(!c)return;
 const p=c.params;
 for(const [id,value]of Object.entries({topk:p.target_k,draftTopk:p.draft_k,nodes:Math.max(1,Math.ceil(p.target_ep/p.ranks_per_node)),depth:p.depth,hca:p.hca,targetDp:p.target_dp,targetCards:p.target_devices,overhead:14}))$(id).value=value;
 $('topk').removeAttribute('max');$('draftTopk').removeAttribute('max');
 renderEstimates();
}
function initializeCalculator(){
 $('baseline').replaceChildren();
 for(const c of DATA.cases){const option=document.createElement('option');option.value=c.id;option.textContent=c.id+' · '+c.rank;$('baseline').append(option);}
 $('baseline').onchange=configureCase;
 initializeTrendControls();
 for(const id of ['topk','draftTopk','nodes','depth','hca','targetDp','targetCards','overhead','gmmMethod','dcMethod'])$(id).addEventListener('input',renderEstimates);
 $('reset').onclick=()=>{$('gmmMethod').value='topk';$('dcMethod').value='method1';configureCase();};
 for(const id of ['metric','api'])$(id).onchange=renderProfiling;
 $('api').replaceChildren();for(const value of ['all',...[...new Set(DATA.batch.cases.map(c=>String(c.api_server_count)))]] ) {const option=document.createElement('option');option.value=value;option.textContent=value==='all'?'全部':value==='null'?'未声明':value;$('api').append(option);}
 const exportRows=all=>{
  const p=inputs(),rows=[['case','源Rank','GMM方法','Dispatch/Combine方法','层类别','算子','实测平均ms/层','估计平均ms/层','增加ms/层','平均每层增加%','主TopK','草稿TopK','节点','源主层数','目标主层数','源减层Duration ms/周期','目标全层Duration ms/周期','不可用原因']];
  for(const c of DATA.cases)for(const method of all?['method1','method2','measured']:[p.dcMethod]){
   const r=estimate(c,{...p,dcMethod:method});
   for(const row of layerOperatorComparisons(c,r))rows.push([c.id,c.rank,p.gmmMethod,dcNames[method],row.role,row.operator,row.source,row.target,row.increase,row.percent,p.k,p.dk,p.nodes,c.params.source_layers,p.depth,r.base,r.full,r.reason]);
  }
  csv('平均每层算子对照.csv',rows);
 };
 $('exportEstimates').onclick=()=>exportRows(false);$('exportScenarios').onclick=()=>exportRows(true);
 $('exportProfiling').onclick=()=>{const rows=profilingRows();const fields=rows.length?Object.keys(rows[0]):[];csv('本地HC周期总览.csv',[fields,...rows.map(r=>fields.map(f=>r[f]))]);};
 const sourceSummary=(DATA.source.kind==='offline_kernel_csv'?'数据链路为原始 kernel_details.csv → 周期与算子解析 → 全层外推 → HTML。':'数据来源为已有原生统计结果。')+' 已记录 '+DATA.source.captures+' 份采集、'+DATA.source.cycles+' 个保留完整周期。'+(DATA.source.failed_cases?' '+DATA.source.failed_cases+' 组解析失败，原因见“来源与复核”。':'');
 $('analysisSource').textContent=sourceSummary;
 if(DATA.source.archive_roots?.length)$('analysisSource').textContent+=' 源包目录（解析时记录） '+DATA.source.archive_roots.join('、')+'。';
 $('sourceInfo').textContent=sourceSummary+' 解析版本 '+DATA.source.parser_version+'。解析结果来源 '+DATA.source.path+' · SHA256 '+DATA.source.sha256+' · profiling-analyze '+DATA.version+'。逐采集路径与哈希见“来源与复核”主题。';
 if(DATA.source.archives?.length)$('sourceInfo').textContent+=' 源压缩包 '+DATA.source.archives.map(archive=>archive.path+' · SHA256 '+archive.sha256).join('\n');
 if(!DATA.cases.length){document.querySelectorAll('#estimate input,#estimate select,#reset').forEach(control=>{control.value='';control.disabled=true;});renderEstimates();renderProfiling();return;}
 configureCase();renderProfiling();
}
