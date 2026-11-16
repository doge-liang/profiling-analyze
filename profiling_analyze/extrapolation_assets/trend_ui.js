const estimateMetrics=[['full','完整周期'],['tpot','TPOT（配置 Neff）'],['throughput','单物理卡吞吐（配置 Neff）'],['gmm','GroupMatMul 平均每层耗时'],['dispatch','Dispatch 平均每层耗时'],['combine','Combine 平均每层耗时']];
function fillOptions(id,options,preferred){
 const select=$(id),previous=preferred??select.value;
 select.replaceChildren();
 for(const [value,label]of options){const option=document.createElement('option');option.value=String(value);option.textContent=label;select.append(option);}
 if(options.some(([value])=>String(value)===String(previous)))select.value=String(previous);
}
function trendContext(c){return DATA.batch.cases.find(row=>row.case===c.id);}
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
function renderTrendPanel(axis,p){
 const isS=axis==='s',fixedId=isS?'fixedBs':'fixedS',apiId=isS?'trendApiS':'trendApiBs',cohortId=isS?'trendCohortS':'trendCohortBs';
 const kind=$(isS?'trendKindS':'trendKindBs').value;
 const selected=DATA.cases.filter(c=>{
  const context=trendContext(c);
  return (isS?c.bs:c.s)===Number($(fixedId).value)&&($(apiId).value==='all'||String(context?.api_server_count??null)===$(apiId).value)&&($(cohortId).value==='all'||String(context?.comparison_group??0)===$(cohortId).value);
 });
 const groups=new Map();
 for(const c of selected){const context=trendContext(c),key=String(context?.comparison_group??0)+' / API '+(context?.api_server_count??'未声明');if(!groups.has(key))groups.set(key,[]);groups.get(key).push(c);}
 const variants=['method1','method2','measured'],methodColors=['#245bce','#ce9145','#8859bc'];
 const id=isS?'sTrend':'bsTrend';
 for(const [metric]of estimateMetrics){
  const series=[];
  const methods=metric==='gmm'?['method1']:variants;
  for(const [group,cases]of groups)for(const method of methods){
   const index=variants.indexOf(method);
   const points=cases.map(c=>{
    const result=estimate(c,{...p,dcMethod:method});
    const value=['gmm','dispatch','combine'].includes(metric)?result.types[kind].target[metric]:metricValue(result,c,metric);
    return {x:isS?c.s:c.bs,y:value};
   }).sort((a,b)=>a.x-b.x);
   const label=metric==='gmm'?'GroupMatMul · '+(p.gmmMethod==='topk'?'TopK 比例外推':'沿用实测'):dcNames[method];
   series.push({label:label+(groups.size>1?' · '+group:''),points,color:methodColors[index],dashed:group.includes('API 4')});
  }
  const unit=metric==='throughput'?'token/s/物理卡':metric==='tpot'?'ms/token':['gmm','dispatch','combine'].includes(metric)?'ms/层':'ms/周期';
  const yTitles={full:'完整周期（ms/周期）',tpot:'TPOT（ms/token）',throughput:'单物理卡吞吐（token/s/卡）',gmm:'GMM 平均每层耗时（ms/层）',dispatch:'Dispatch 平均每层耗时（ms/层）',combine:'Combine 平均每层耗时（ms/层）'};
  chart(id+'-'+metric,series,{unit,xTitle:isS?'投机步长 S':'每 DP Batch',yTitle:yTitles[metric]});
  $(id+'-'+metric+'Legend').innerHTML=series.map(s=>`<span class="${s.dashed?'dashed':''}" style="--c:${s.color}">${safe(s.label)}</span>`).join('');
 }
 const xValues=new Set(selected.map(c=>isS?c.s:c.bs));
 const scopes=[...new Set(selected.map(c=>trendContext(c)?.comparison_scope).filter(Boolean))];
 const condition=$(cohortId).disabled?`采样条件相同（${scopes.join('；')||'条件组 '+$(cohortId).value}），共 ${selected.length} 组采样` : $(cohortId).selectedOptions[0]?.textContent;
 $(id+'Note').textContent=`固定 ${isS?'每 DP Batch':'S'}=${$(fixedId).value}，API=${$(apiId).selectedOptions[0]?.textContent}。${condition}。算子指标为${$(isS?'trendKindS':'trendKindBs').selectedOptions[0]?.textContent}的平均每层耗时。${xValues.size<2?'当前条件只有一个档位，显示对应估算点。':'折线按同一 API 与采样条件连接。'} 缺少参考的估算保留空缺。`;
}
function renderTrendPanels(p){renderTrendPanel('s',p);renderTrendPanel('bs',p);}
function initializeTrendControls(){
 fillOptions('fixedBs',[...new Set(DATA.cases.map(c=>c.bs))].sort((a,b)=>a-b).map(value=>[value,value]));
 const steps=[...new Set(DATA.cases.map(c=>c.s))].sort((a,b)=>DATA.cases.filter(c=>c.s===b).length-DATA.cases.filter(c=>c.s===a).length);
 fillOptions('fixedS',steps.map(value=>[value,value]));
 for(const id of ['trendKindS','trendKindBs'])fillOptions(id,[['HCA','主模型 HCA'],['CSA','主模型 CSA'],['SWA','草稿 SWA']],'HCA');
 for(const axis of ['s','bs']){
  const fixed=axis==='s'?'fixedBs':'fixedS',api=axis==='s'?'trendApiS':'trendApiBs',cohort=axis==='s'?'trendCohortS':'trendCohortBs';
  updateTrendControls(axis);
  const refreshPanel=()=>{updateTrendControls(axis);renderTrendPanel(axis,inputs());};
  $(fixed).onchange=refreshPanel;
  $(api).onchange=refreshPanel;
  $(cohort).onchange=()=>renderTrendPanel(axis,inputs());
  $(axis==='s'?'trendKindS':'trendKindBs').onchange=()=>renderTrendPanel(axis,inputs());
 }
 for(const id of ['operatorKind','operatorView','resourceDimension'])$(id).onchange=renderOperatorDiagnostics;
 $('closureDetails').addEventListener('toggle',()=>{if($('closureDetails').open)charts.forEach(c=>c.draw());});
}
