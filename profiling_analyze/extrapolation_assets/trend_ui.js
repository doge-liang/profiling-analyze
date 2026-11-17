const estimateMetrics=[['full','完整周期'],['tpot','TPOT（配置 Neff）'],['throughput','单物理卡吞吐（配置 Neff）'],['gmm','GroupMatMul 平均每层耗时'],['dispatch','Dispatch 平均每层耗时'],['combine','Combine 平均每层耗时']];
function fillOptions(id,options,preferred){
 const select=$(id),previous=preferred??select.value;
 select.replaceChildren();
 for(const [value,label]of options){const option=document.createElement('option');option.value=String(value);option.textContent=label;select.append(option);}
 if(options.some(([value])=>String(value)===String(previous)))select.value=String(previous);
}
function trendContext(c){return DATA.batch.cases.find(row=>row.case===c.id);}
function renderFullModelComparison(parameters, axis='s') {
 const bySpeculativeStep = axis === 's';
 const prefix = bySpeculativeStep ? 'fullModel' : 'fullModelBatch';
 const local = {...scopedInputs(prefix, undefined, parameters), targetDp:numericInput(prefix+'Dp')};
 const axisValues = [...new Set(DATA.cases.map(item => bySpeculativeStep ? item.s : item.bs))].sort((a, b) => a - b);
 const groups = new Map();
 const reasons = new Set();
 const conditions = new Set();
 const statistics = [];
 for (const item of DATA.cases) {
  const context = trendContext(item);
  const condition = `条件组 ${context?.comparison_group ?? 0} / API ${context?.api_server_count ?? '未声明'}`;
  const seriesValue = bySpeculativeStep ? item.bs : item.s;
  const key = JSON.stringify([seriesValue, condition]);
  conditions.add(condition);
  if (!groups.has(key)) groups.set(key, {value: seriesValue, condition, rows: []});
  const result = estimate(item, local);
  if (!result.available) reasons.add(result.reason);
  const row={x:bySpeculativeStep?item.s:item.bs,duration:result.full,
   tpot:metricValue(result,item,'tpot',local),throughput:metricValue(result,item,'throughput',local)};
  groups.get(key).rows.push(row);
  statistics.push({...row,case:item.id,bs:item.bs,s:item.s,neff:item.neff});
 }
 const orderedGroups=[...groups.values()].sort((a,b)=>a.value-b.value||a.condition.localeCompare(b.condition));
 const metrics=[
  {id:'',field:'duration',unit:'ms/周期',title:'目标全层周期（ms/周期）'},
  {id:'Tpot',field:'tpot',unit:'ms/token',title:'TPOT（ms/token）'},
  {id:'Throughput',field:'throughput',unit:'token/s/物理卡',title:'单物理卡吞吐（token/s/卡）'},
 ];
 for(const metric of metrics){
  const series=orderedGroups.map((group,index)=>({
   label:`${bySpeculativeStep?'每 DP Batch Size':'投机步长'} ${group.value}`+(conditions.size>1?' · '+group.condition:''),
   color:colors[index%colors.length],
   points:axisValues.flatMap(value=>{
    const matches=group.rows.filter(row=>row.x===value);
    return matches.length?matches.map(row=>({x:value,y:row[metric.field]})):[{x:value,y:null}];
   }),
  }));
  chart(prefix+metric.id+'Chart',series,{
   unit:metric.unit,
   xTitle:bySpeculativeStep?'投机步长（候选 token 数）':'每 DP Batch Size',
   yTitle:metric.title,
  });
  $(prefix+metric.id+'Legend').innerHTML=series.map(item=>`<span style="--c:${item.color}">${safe(item.label)}</span>`).join('');
 }
 const draftLayers = [...new Set(DATA.cases.map(item => item.params.draft_layers))].join('、');
 $(prefix + 'Scope').textContent = `目标 ${parameters.depth} 主层＋${draftLayers} 草稿层，主/草稿 TopK=${parameters.k}/${parameters.dk}，EP 组节点数=${parameters.nodes}。按相同 API 和采样条件连线。`
  + (axisValues.length === 1 ? ' 当前只有一个横轴档位，显示对应估算点。' : '')
  + ' TPOT 与吞吐分别使用各采样的配置 Neff（含 bonus）。'
  + (reasons.size ? ' 不可用原因 ' + [...reasons].join('；') : '');
 const invalidDp=!Number.isSafeInteger(local.targetDp)||local.targetDp<1||DATA.cases.some(item=>local.targetDp>parameters.targetCards*item.params.target_chips);
 $(prefix+'ThroughputScope').textContent=invalidDp?
  '请填写有效的本图目标 DP。超出共享物理卡数对应逻辑预算的采样点不可用。':
  `目标 DP=${local.targetDp}，物理卡=${parameters.targetCards}。按配置 Neff 和固定周期换算，DP 引起的工作量与调度变化需对应采样补充。`;
 statistics.sort((a,b)=>a.bs-b.bs||a.s-b.s||a.case.localeCompare(b.case));
 $(prefix+'Statistics').innerHTML='<table><thead><tr><th>每 DP Batch Size</th><th>投机步长</th><th>完整周期 ms</th><th>TPOT ms/token</th><th>单物理卡吞吐 token/s/卡</th><th>配置 Neff</th><th>采样</th></tr></thead><tbody>'+
  statistics.map(row=>`<tr><td>${row.bs}</td><td>${row.s}</td><td>${n(row.duration)}</td><td>${n(row.tpot)}</td><td>${n(row.throughput)}</td><td>${n(row.neff)}</td><td>${safe(row.case)}</td></tr>`).join('')+'</tbody></table>';
}
function updateTrendControls(axis){
 const fixedId=axis==='s'?'fixedBs':'fixedS',apiId=axis==='s'?'trendApiS':'trendApiBs',cohortId=axis==='s'?'trendCohortS':'trendCohortBs';
 const eligible=DATA.cases.filter(c=>(axis==='s'?c.bs:c.s)===Number($(fixedId).value));
 const apiCounts=new Map();for(const c of eligible){const api=String(trendContext(c)?.api_server_count??null);apiCounts.set(api,(apiCounts.get(api)||0)+1);}
 const apis=[...apiCounts].sort((a,b)=>b[1]-a[1]);
 const apiOptions=apis.map(([api])=>[api,api==='null'?'未声明':api]);
 if(apis.length>1)apiOptions.push(['all','全部 API，分别成线']);
 fillOptions(apiId,apiOptions);
 $(apiId).disabled=apis.length<2;
 $(apiId).parentElement.hidden=apis.length<2;
 const selected=eligible.filter(c=>$(apiId).value==='all'||String(trendContext(c)?.api_server_count??null)===$(apiId).value);
 const cohortCounts=new Map();for(const c of selected){const group=String(trendContext(c)?.comparison_group??0);cohortCounts.set(group,(cohortCounts.get(group)||0)+1);}
 const cohorts=[...cohortCounts].sort((a,b)=>b[1]-a[1]);
 const cohortOptions=cohorts.map(([group,count])=>[group,`条件组 ${group} · ${count} 组采样`]);
 if(cohorts.length>1)cohortOptions.push(['all','全部条件，分别成线']);
 fillOptions(cohortId,cohortOptions);
 $(cohortId).disabled=cohorts.length<2;
 $(cohortId).parentElement.hidden=cohorts.length<2;
}
function renderTrendPanel(axis,shared){
 const isS=axis==='s',fixedId=isS?'fixedBs':'fixedS',apiId=isS?'trendApiS':'trendApiBs',cohortId=isS?'trendCohortS':'trendCohortBs';
 const kind=$(isS?'trendKindS':'trendKindBs').value;
 const id=isS?'sTrend':'bsTrend';
 const p={...scopedInputs(id,'method1',shared),targetDp:numericInput(isS?'throughputDpS':'throughputDpBs')};
 const selected=DATA.cases.filter(c=>{
  const context=trendContext(c);
  return (isS?c.bs:c.s)===Number($(fixedId).value)&&($(apiId).value==='all'||String(context?.api_server_count??null)===$(apiId).value)&&($(cohortId).value==='all'||String(context?.comparison_group??0)===$(cohortId).value);
 });
 const groups=new Map();
 for(const c of selected){const context=trendContext(c),key=String(context?.comparison_group??0)+' / API '+(context?.api_server_count??'未声明');if(!groups.has(key))groups.set(key,[]);groups.get(key).push(c);}
 const variants=['method1','method2','measured'],methodColors=['#245bce','#ce9145','#8859bc'];
 for(const [metric]of estimateMetrics){
  const series=[];
  const methods=metric==='gmm'?['method1']:variants;
  for(const [group,cases]of groups)for(const method of methods){
   const index=variants.indexOf(method);
   const points=cases.map(c=>{
    const result=estimate(c,{...p,dcMethod:method});
    const value=['gmm','dispatch','combine'].includes(metric)?(kind==='MAIN'?result.mainTotals[metric]:result.types[kind].target[metric]):metricValue(result,c,metric,p);
    return {x:isS?c.s:c.bs,y:value};
   }).sort((a,b)=>a.x-b.x);
   const label=metric==='gmm'?'GroupMatMul · '+(p.gmmMethod==='topk'?'TopK 比例外推':'沿用实测'):dcNames[method];
   series.push({label:label+(groups.size>1?' · '+group:''),points,color:methodColors[index],dashed:group.includes('API 4')});
  }
  const operatorMetric=['gmm','dispatch','combine'].includes(metric);
  const whole=operatorMetric&&kind==='MAIN';
  const unit=metric==='throughput'?'token/s/物理卡':metric==='tpot'?'ms/token':operatorMetric?(whole?'ms':'ms/层'):'ms/周期';
  const yTitles={full:'完整周期（ms/周期）',tpot:'TPOT（ms/token）',throughput:'单物理卡吞吐（token/s/卡）',gmm:'GMM 平均每层耗时（ms/层）',dispatch:'Dispatch 平均每层耗时（ms/层）',combine:'Combine 平均每层耗时（ms/层）'};
  if(operatorMetric){
   const name={gmm:'GroupMatMul',dispatch:'Dispatch',combine:'Combine'}[metric];
   if(whole)yTitles[metric]=name+' 累计耗时（ms/主模型全层）';
   $(id+'-'+metric+'Title').textContent=name+(whole?' Target 主模型全层累计耗时':' 平均每层耗时');
  }
  chart(id+'-'+metric,series,{unit,xTitle:isS?'投机步长（候选 token 数）':'每 DP Batch Size',yTitle:yTitles[metric]});
  $(id+'-'+metric+'Legend').innerHTML=series.map(s=>`<span class="${s.dashed?'dashed':''}" style="--c:${s.color}">${safe(s.label)}</span>`).join('');
 }
 const xValues=new Set(selected.map(c=>isS?c.s:c.bs));
 const scopes=[...new Set(selected.map(c=>trendContext(c)?.comparison_scope).filter(Boolean))];
 const condition=$(cohortId).disabled?`采样条件相同（${scopes.join('；')||'条件组 '+$(cohortId).value}），共 ${selected.length} 组采样` : $(cohortId).selectedOptions[0]?.textContent;
 const operatorScope=kind==='MAIN'?`Target 主模型全层累计，HCA ${p.hca} 层＋CSA ${p.depth-p.hca} 层`:`${$(isS?'trendKindS':'trendKindBs').selectedOptions[0]?.textContent}的平均每层耗时`;
 $(id+'Note').textContent=`固定 ${isS?'每 DP Batch Size':'投机步长'}=${$(fixedId).value}，API=${$(apiId).selectedOptions[0]?.textContent}。${condition}。算子三图为${operatorScope}。统计范围控件作用于 GroupMatMul、Dispatch、Combine 三图。${xValues.size<2?'当前条件只有一个档位，显示对应估算点。':'折线按同一 API 与采样条件连接。'} 缺少参考的估算保留空缺。`;
 const invalidDp=!Number.isSafeInteger(p.targetDp)||p.targetDp<1||selected.some(c=>p.targetDp>p.targetCards*c.params.target_chips);
 $(id+'-throughputScope').textContent=invalidDp?'请填写有效的本图目标 DP，并满足共享物理卡数对应的逻辑 NPU 预算。':`按固定周期换算，目标 DP=${p.targetDp}，物理卡=${p.targetCards}。DP 引起的工作量与调度影响需对应采样补充。`;
}
function renderTrendPanels(p){renderFullModelComparison(p,'s');renderFullModelComparison(p,'bs');renderTrendPanel('s',p);renderTrendPanel('bs',p);}
function initializeTrendControls(){
 for (const [axis, prefix] of [['s', 'fullModel'], ['bs', 'fullModelBatch']]) {
  $(prefix+'Dp').value=DATA.cases[0]?.params.target_dp??'';
  $(prefix+'Dp').oninput=()=>renderFullModelComparison(targetInputs(),axis);
  initializeMethodControls(prefix,()=>renderFullModelComparison(targetInputs(),axis));
 }
 fillOptions('fixedBs',[...new Set(DATA.cases.map(c=>c.bs))].sort((a,b)=>a-b).map(value=>[value,value]));
 const steps=[...new Set(DATA.cases.map(c=>c.s))].sort((a,b)=>DATA.cases.filter(c=>c.s===b).length-DATA.cases.filter(c=>c.s===a).length);
 fillOptions('fixedS',steps.map(value=>[value,value]));
 for(const id of ['trendKindS','trendKindBs'])fillOptions(id,[['MAIN','Target 主模型全层（HCA＋CSA）'],['HCA','主模型 HCA'],['CSA','主模型 CSA'],['SWA','草稿 SWA']],'MAIN');
 for(const axis of ['s','bs']){
  const fixed=axis==='s'?'fixedBs':'fixedS',api=axis==='s'?'trendApiS':'trendApiBs',cohort=axis==='s'?'trendCohortS':'trendCohortBs';
  updateTrendControls(axis);
  const refreshPanel=()=>{updateTrendControls(axis);renderTrendPanel(axis,targetInputs());};
  $(fixed).onchange=refreshPanel;
  $(api).onchange=refreshPanel;
  $(cohort).onchange=()=>renderTrendPanel(axis,targetInputs());
  $(axis==='s'?'trendKindS':'trendKindBs').onchange=()=>renderTrendPanel(axis,targetInputs());
  initializeMethodControls(axis==='s'?'sTrend':'bsTrend',()=>renderTrendPanel(axis,targetInputs()),{dcSelector:false,allDcMethods:true});
  $(axis==='s'?'throughputDpS':'throughputDpBs').oninput=()=>renderTrendPanel(axis,targetInputs());
 }
 for(const id of ['operatorKind','operatorView','resourceDimension'])$(id).onchange=renderOperatorDiagnostics;
 $('closureDetails').addEventListener('toggle',()=>{if($('closureDetails').open)charts.forEach(c=>c.draw());});
 $('estimateDetails').addEventListener('toggle',()=>{if($('estimateDetails').open)charts.forEach(c=>c.draw());});
}
