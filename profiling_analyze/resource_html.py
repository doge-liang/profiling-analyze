"""Resource table and per-step cross-rank chart for the offline report."""

RESOURCE_JS = r'''
function resourceData(){
 if(D.rank_resources)return D.rank_resources;
 const rank=String(D.rank_overview?.reference_rank??meta.rank_id??'local');
 return {rank_ids:rankOverviewData().rank_ids,available_rank_ids:[rank],definitions:D.resource_definitions,samples:views.filter(v=>v.selection!=='overview').map(v=>({rank_id:rank,step_id:v.selection,scope:v.scope,metrics:Object.fromEntries(array(D.resource_definitions).map(d=>{const r=obj(v.resources);return [d.key,obj(obj(r.counters)[d.key])?.metric??obj(r.estimates)[d.key]??obj(v.metrics)[d.key]??{value:null}];}))}))};
}
function resourcePoints(v,definition){
 const data=resourceData(),joined=rankOverviewData(),ids=new Set(array(v.step_ids));
 const groups=new Map(array(joined.aligned_steps).map(g=>[g.step_id,g]));
 const index=new Map(array(data.samples).filter(s=>s.scope===state.scope).map(s=>[JSON.stringify([s.rank_id,s.step_id]),s]));
 return chronological.filter(s=>ids.has(s.step_id)).filter(s=>!joined.selection||groups.get(s.step_id)?.eligible===true).filter(s=>!(v.selection==='overview'&&groups.get(s.step_id)?.excluded_from_overview)).map(step=>{
  const group=groups.get(step.step_id),samples=array(data.rank_ids).map(rank=>{
   const metric=obj(obj(index.get(JSON.stringify([rank,obj(group?.rank_steps)[rank]]))?.metrics)[definition.key]);
   return {rank_id:rank,ns:numeric(metric.value),weight:numeric(metric.denominator_ns),coverage:obj(metric.coverage)};
  });
  return {step,samples,...summarizeRankValues(samples)};
 });
}
function resourceTableStatistics(points,definition,ranks){
 const totals=ranks.map(rank=>{
  const samples=points.map(p=>p.samples.find(s=>s.rank_id===rank));
  let ns=null;
  if(samples.length&&samples.every(s=>s&&s.ns!==null)){
   if(definition.aggregation==='sum')ns=samples.reduce((n,s)=>n+s.ns,0);
   else if(samples.every(s=>s.weight!==null&&s.weight>0))ns=samples.reduce((n,s)=>n+s.ns*s.weight,0)/samples.reduce((n,s)=>n+s.weight,0);
  }
  return {rank_id:rank,ns};
 });
 const result={...summarizeRankValues(totals),totals};
 if(definition.aggregation!=='sum')result.total=null;
 return result;
}
function resourceTables(v){
 const data=resourceData(),definitions=array(data.definitions),ranks=array(data.rank_ids);
 if(!definitions.some(d=>d.key===state.resourceMetric))state.resourceMetric='compute_estimate_pct';
 const points=resourcePoints(v,definitions[0]),count=points.length;
 $('resource-context').textContent='统计范围：'+scopeLabel(state.scope)+'，'+count+' 个'+(rankOverviewData().selection?'共同有效':'所选')+' step，'+ranks.length+' 个 rank；已提供资源明细 '+array(data.available_rank_ids).length+' / '+ranks.length+'。'+(ranks.length===1?'单 Rank 下三条趋势线重合。':'每卡平均、单卡最大和单卡最小均在 rank 维度计算。');
 for(const source of ['measured','estimated']){
  const parent=reset('resource-'+source),records=definitions.filter(d=>d.source===source).map(d=>({definition:d,points:resourcePoints(v,d)}));
  const t=table(parent,['资源','指标（点击查看趋势）','单位','各卡合计','每卡平均','单卡最大','单卡最小','有效 rank'],records.map(r=>{
   const d=r.definition,stats=resourceTableStatistics(r.points,d,ranks);r.stats=stats;
   const button=create('button',d.label,'operator-button');button.type='button';button.setAttribute('aria-pressed',String(d.key===state.resourceMetric));button.addEventListener('click',()=>{state.resourceMetric=d.key;resources(currentView('resources'));});
   const display=n=>n===null?(count?'未提供':'未纳入'):fmt(n/d.divisor,4);
   return [d.resource,button,d.unit,d.aggregation==='sum'?display(stats.total):'不适用',display(stats.mean),display(stats.max),display(stats.min),stats.count+' / '+ranks.length];
  }));
  Array.from(t.querySelectorAll('tbody tr')).forEach((tr,i)=>{const r=records[i];tr.setAttribute('data-resource-metric',r.definition.key);tr.setAttribute('data-selected',String(r.definition.key===state.resourceMetric));for(const key of ['total','mean','max','min'])if(r.stats[key]!==null)tr.setAttribute('data-'+key,r.stats[key]);});
 }
 const parent=reset('resource-definitions');
 table(parent,['资源 / 指标','计算方式与限制','当前范围的记录覆盖'],definitions.map(d=>{
  const samples=resourcePoints(v,d).flatMap(p=>p.samples),coverages=samples.map(s=>s.coverage),valid=coverages.reduce((n,c)=>n+(numeric(c.valid_count??c.covered_count)??0),0),missing=coverages.reduce((n,c)=>n+(numeric(c.missing_count)??0),0);
  const duration=coverages.reduce((n,c)=>n+(numeric(c.covered_kernel_duration_ns)??0),0),total=coverages.reduce((n,c)=>n+(numeric(c.total_kernel_duration_ns)??0),0);
  const hasCoverage=coverages.some(c=>c.valid_count!==undefined||c.covered_count!==undefined);
  return [d.resource+' / '+d.label,d.description,hasCoverage?'有效记录 '+valid+'，缺失或不支持 '+missing+(total?'；算子累计时间覆盖 '+fmt(duration/total*100,2)+'%':''):'未提供记录覆盖'];
 }));
 note(parent,'累计比较纳入所选 Step 指标齐全的 Rank。估算覆盖已支持算子，覆盖率按记录数或累计耗时计算；FLOPs 覆盖率未提供。');
 for(const [key,label]of [['resource_statistics_csv','资源统计 CSV'],['resource_trends_csv','资源趋势 CSV']])if(D.assets?.[key]){const link=create('a',label+' ');link.href=D.assets[key];link.setAttribute('download','');parent.append(link);}
}
function resourceTrend(v){
 const data=resourceData(),definitions=array(data.definitions),selector=reset('resource-trend-metric');
 for(const d of definitions){const option=create('option',(d.source==='measured'?'实测':'估算')+' · '+d.resource+' / '+d.label);option.value=d.key;selector.append(option);}
 selector.value=state.resourceMetric;
 const d=definitions.find(d=>d.key===state.resourceMetric),points=resourcePoints(v,d),parent=reset('resource-trend-chart');
 $('resource-trend-note').textContent=d.label+'（'+d.unit+'）：横轴为 step，三条线分别为同一 step 在各 rank 上的平均、最大、最小。缺失值不补零，悬浮查看有效 rank 及极值对应的卡。';
 const series=[['mean','平均值','#2366c8',''],['max','最大值','#9c660b','7 4'],['min','最小值','#60728a','2 4']],legend=reset('resource-trend-legend');
 for(const [,name,color,dash]of series){const item=create('span'),sample=document.createElementNS('http://www.w3.org/2000/svg','svg');sample.setAttribute('width',32);sample.setAttribute('height',12);shape(sample,'line',{x1:1,y1:6,x2:30,y2:6,stroke:color,'stroke-width':2.5,'stroke-dasharray':dash});item.append(sample,document.createTextNode(' '+name));legend.append(item);}
 const valid=points.filter(p=>p.count);if(!valid.length){empty(parent,points.length?'当前指标未提供可比较的值。'+d.description:'当前 step 未纳入共同统计。');return;}
 const w=1060,h=330,left=78,right=1030,top=35,bottom=268;
 const axis=trendAxis(valid.reduce((m,p)=>Math.min(m,p.min/d.divisor),Infinity),valid.reduce((m,p)=>Math.max(m,p.max/d.divisor),-Infinity));
 const x=i=>points.length===1?(left+right)/2:left+i*(right-left)/(points.length-1),y=n=>bottom-(n/d.divisor-axis.lower)/(axis.upper-axis.lower)*(bottom-top),chart=svg(parent,w,h,d.label+'各 rank 平均、最大、最小趋势');
 shape(chart,'text',{x:left,y:18},d.unit+' · 纵轴随数据范围缩放');
 axis.ticks.forEach((value,i)=>{const py=y(value*d.divisor);shape(chart,'line',{x1:left,y1:py,x2:right,y2:py,stroke:i?'#e4ebf3':'#9bacc0'});shape(chart,'text',{x:left-12,y:py+4,'text-anchor':'end'},axis.label(value));});
 const stride=Math.max(1,Math.ceil(points.length/10));points.forEach((p,i)=>{if(i%stride===0||i===points.length-1)shape(chart,'text',{x:x(i),y:bottom+24,'text-anchor':'middle'},String(p.step.step_id).split(':').pop());});shape(chart,'text',{x:(left+right)/2,y:h-12,'text-anchor':'middle'},'step');
 for(const [key,name,color,dash]of series){
  let segment=[];const flush=()=>{if(segment.length>1)shape(chart,'polyline',{'data-series':key,points:segment.join(' '),fill:'none',stroke:color,'stroke-width':key==='mean'?2.5:1.8,'stroke-dasharray':dash});segment=[];};
  points.forEach((p,i)=>{if(p[key]===null){flush();return;}segment.push(x(i)+','+y(p[key]));});flush();
  points.forEach((p,i)=>{if(p[key]===null)return;const extrema=key==='mean'?'':'；rank '+p.samples.filter(s=>s.ns===p[key]).map(s=>s.rank_id).join('、'),title=p.step.step_id+'；'+name+' '+fmt(p[key]/d.divisor,4)+' '+d.unit+'；有效 rank '+p.count+' / '+data.rank_ids.length+extrema;
   const point=shape(chart,'g',{'data-statistic':key,'data-step-id':p.step.step_id,'data-value':p[key],'aria-label':title});shape(point,'title',{},title);selectable(point,'step',p.step.step_id,()=>chooseStep(p.step.step_id,'resources'));
   if(key==='max')shape(point,'rect',{x:x(i)-3,y:y(p[key])-3,width:6,height:6,fill:color});else if(key==='min')shape(point,'path',{d:'M '+x(i)+' '+(y(p[key])-4)+' l 4 7 h -8 Z',fill:color});else shape(point,'circle',{cx:x(i),cy:y(p[key]),r:3.5,fill:color,stroke:'white','stroke-width':1});
  });
 }
}
'''
