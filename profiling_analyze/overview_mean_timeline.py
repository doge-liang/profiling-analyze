"""Mean phase durations using the existing Host/NPU timeline presentation."""

from .overview_free_timeline import FREE_TIMELINE_JS

MEAN_TIMELINE_JS = r'''
const overviewUnclassifiedCache=new Map();
function overviewMeanUnclassified(rank,sid){
 const key=JSON.stringify([rank,sid]);if(overviewUnclassifiedCache.has(key))return overviewUnclassifiedCache.get(key);
 const report=stageRankReport(rank),bundle=obj(supplementaryFor(rank)),records=Array.isArray(bundle.phase_samples)?bundle.phase_samples:array(obj(obj(report).drilldown).phase_samples);
 const groups=overviewPhaseTraceGroups(records.filter(s=>s.step_id===sid&&s.side==='npu')),valid=groups.filter(g=>g.windows.length);
 const ns=valid.length===1?Number(overviewTraceUnion(valid[0].events.filter(e=>e.stage==='unclassified').map(e=>[e.a,e.b])).reduce((sum,[a,b])=>sum+b-a,0n)):null;
 overviewUnclassifiedCache.set(key,ns);return ns;
}
function overviewMeanPhaseRecords(selected){
 const ids=new Set(selected.map(s=>s.step_id)),v=currentView('overview'),records=stageOverviewCatalog.map(definition=>{const points=stageOverviewSamples(v,definition[0],ids);return {definition,points,stats:rankTableStatistics(points)};});
 const data=rankOverviewData(),groups=new Map(array(data.aligned_steps).map(g=>[g.step_id,g]));
 const points=selected.map(step=>({step,samples:array(data.rank_ids).map(rank=>{const sid=obj(groups.get(step.step_id)?.rank_steps)[rank];return {rank_id:rank,ns:sid?overviewMeanUnclassified(rank,sid):null};})})),stats=rankTableStatistics(points);
 if(stats.stepMean!==null&&stats.stepMean>0)records.push({definition:['npu_unclassified_ns','其他已观测活动','NPU侧耗时统计','npu','unclassified',null,'已核验设备窗口内，扣除展示阶段和 Free 后的活动；可能包含其他 Step 的任务。'],points,stats});
 return records;
}
function overviewRenderMeanTimeline(selected){
 const records=overviewMeanPhaseRecords(selected),ranks=array(rankOverviewData().rank_ids),root=reset('overview-pipeline-phases');overviewPhaseTraceState.key=null;reset('overview-phase-trace-selection');
 if(!selected.length){$('overview-phase-trace-context').textContent='当前筛选范围没有可用于平均统计的共同 Step。';reset('overview-phase-trace-legend');reset('overview-pipeline-phase-table');reset('overview-pipeline-averages');empty(root,'无可用的共同 Step。');return;}
 const npuSplit=overviewMeanNpuSplit(selected),laneDefinitions=[['host','Host · 平均 Step',['tokenizer','input_prepare','dispatch','output_return','detokenizer'],false]];
 if(!npuSplit.available)laneDefinitions.push(['npu','NPU · 阶段总量（Free 位置缺少证据）',['input_prepare','target','sampling_verify','draft','free','unclassified'],true]);
 const lanes=laneDefinitions.map(([side,title,order,independent])=>{
  let cursor=0;const rows=order.map(stage=>records.find(r=>r.definition[3]===side&&r.definition[4]===stage)).filter(Boolean).map(record=>{const duration=record.stats.stepMean??0,row={...record,start:independent?0:cursor};row.end=row.start+duration;cursor=independent?Math.max(cursor,duration):row.end;return row;});return {side,title,rows,total:cursor,independent};
 });
 const scale=overviewTraceTimeScale(lanes.filter(l=>!l.independent&&l.total>0).map(l=>({start:0n,end:BigInt(Math.ceil(l.total))})),1,0),flowExtent=Number(scale?.extent??1000000n);
 $('overview-phase-trace-context').textContent=ranks.length+' 个已采集 Rank · '+selected.length+' 个共同 Step（'+sectionStepLabel(selected[0].step_id)+' → '+sectionStepLabel(selected.at(-1).step_id)+'）。总览始终跨 Rank 求平均；只选一轮时，平均各 Rank 对应的这一轮。条形长度和标注均为平均耗时。';
 const legend=reset('overview-phase-trace-legend');for(const {definition:d,stats}of records.filter(r=>r.definition[3]==='host'||!npuSplit.available)){const item=create('span',undefined,stats.stepMean===null?'missing':'');item.style.setProperty('--phase-color',overviewPhaseTraceColors[d[4]]);item.append(create('i'),create('span',(d[3]==='host'?'Host ':'NPU ')+d[1]));legend.append(item);}
 const panels=new Map();
 for(const lane of lanes){
  const durationScale=lane.independent&&lane.total>0?overviewTraceTimeScale([{start:0n,end:BigInt(Math.ceil(lane.total))}],1,0):null,extent=lane.independent?Number(durationScale?.extent??1000000n):flowExtent;
  let outer=panels.get(lane.side);if(!outer){outer=create('div',undefined,'phase-trace-clock');outer.dataset.side=lane.side;root.append(outer);outer.append(create('h4',lane.title));panels.set(lane.side,outer);}
 const panel=outer;
 note(panel,lane.independent?'缺少完整阶段边界或已核验 Free，无法按发生位置拆解。暂在同一张图中保留各阶段总量；条形从 0 起表示平均耗时，不表示顺序或发生时刻。':'按流程顺序排列平均耗时；横轴为已统计阶段均值的累计位置，不是原始时间戳或实测端到端时延。','trace-origin');
  const scroll=create('div',undefined,'phase-trace-scroll');panel.append(scroll);const width=1240,labelWidth=285,plotWidth=930,top=42,rowHeight=68,height=top+lane.rows.length*rowHeight+12;
 const chart=svg(scroll,width,height,lane.title+(lane.independent?'阶段总量图':'阶段平均耗时时间线'));chart.dataset.chart=lane.independent?'npu-unsplit-stage-durations':'mean-stage-timeline';chart.dataset.side=lane.side;chart.dataset.axisExtent=extent;
  for(let tick=0;tick<=5;tick++){const x=labelWidth+plotWidth*tick/5;shape(chart,'line',{x1:x,y1:top-8,x2:x,y2:height-12,stroke:'#dce5ef','stroke-dasharray':'3 3'});shape(chart,'text',{x,y:18,'text-anchor':tick===5?'end':'start'},fmt(extent/1e6*tick/5,3)+' ms');}
 shape(chart,'text',{x:labelWidth-15,y:18,'text-anchor':'end'},'平均阶段耗时');
  lane.rows.forEach((row,index)=>{
   const {definition:d,stats}=row,ns=stats.stepMean,y=top+index*rowHeight,disabled=d[4]==='draft'&&ns===null&&obj(obj(D.test_conditions).speculation).enabled===false,label=ns===null?(disabled?'未启用':'未测量'):overviewTraceDuration(ns);
   shape(chart,'text',{x:12,y:y+17},d[1]);shape(chart,'text',{x:labelWidth-15,y:y+17,'text-anchor':'end',class:'mean-stage-duration','data-metric':d[0],'data-mean-ns':ns??'','data-valid-ranks':stats.count},label);
   shape(chart,'line',{x1:12,y1:y+rowHeight-10,x2:width-15,y2:y+rowHeight-10,stroke:'#edf1f6'});
   if(ns===null||ns===0)return;
   const x=labelWidth+row.start/extent*plotWidth,w=ns/extent*plotWidth,color=overviewPhaseTraceColors[d[4]],bar=shape(chart,'rect',{x,y,width:w,height:24,rx:1.5,fill:color,class:'mean-stage-bar','data-metric':d[0],'data-duration-ns':ns,'data-mean-start-ns':row.start,'data-mean-end-ns':row.end,'data-layout':lane.independent?'independent':'flow',tabindex:0,role:'button','aria-label':d[1]+' · 平均 '+label+(lane.independent?' · 分散发生':'')});
   shape(bar,'title',{},d[1]+' · 平均 '+label+' · 有效 Rank '+stats.count+' / '+ranks.length+' · '+selected.length+' 个共同 Step');
   const show=()=>{const p=reset('overview-phase-trace-selection');p.append(create('strong',d[1]+' · 平均 '+label));table(p,['平均耗时','有效 Rank','共同 Step 数','计算方式'],[[label,stats.count+' / '+ranks.length,selected.length,'有效 Rank 的阶段累计耗时之和 ÷ 有效 Rank 数 ÷ 共同 Step 数']]);};bar.addEventListener('click',show);bar.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show();}});
   const labelSize=[...label].reduce((n,c)=>n+(c.charCodeAt(0)>255?11:7),14),center=x+w/2;
   if(w>=labelSize){const text=shape(chart,'text',{x:center,y:y+16,'text-anchor':'middle',class:'trace-duration-label inside'},label);if(['free','unclassified'].includes(d[4]))text.style.fill='#24364f';}
   else{const bx=Math.max(labelWidth,Math.min(labelWidth+plotWidth-labelSize,center-labelSize/2)),by=y+32,g=shape(chart,'g',{'pointer-events':'none'});shape(g,'path',{d:'M '+center+' '+(y+24)+' V '+(by-3)+' H '+(bx+labelSize/2)+' V '+by,fill:'none',stroke:color,'stroke-width':1});shape(g,'rect',{x:bx,y:by,width:labelSize,height:18,rx:3,fill:'#fff',stroke:'#c7d3e1'});shape(g,'text',{x:bx+labelSize/2,y:by+12,'text-anchor':'middle',class:'trace-duration-label outside'},label);}
  });
  if(!lane.independent)note(panel,'各 Rank 先按 Step 统计，再计算阶段平均值；缺测不补零。');
  else if(npuSplit.excluded.length)note(panel,npuSplit.excluded.map(x=>'Rank '+x.rank+'：'+x.reason).join('；'));
 }
 if(npuSplit.available)overviewDrawNpuSplit(root,npuSplit);
 table(reset('overview-pipeline-phase-table'),['侧','阶段','平均耗时','各有效 Rank 累计之和','有效 Rank','共同 Step 数','统计依据'],records.map(({definition:d,stats})=>[d[3]==='host'?'Host':'NPU',d[1],stats.stepMean===null?'未测量':ms(stats.stepMean),stats.total===null?'':ms(stats.total),stats.count+' / '+ranks.length,selected.length,d[6]]));
 const ids=new Set(selected.map(s=>s.step_id)),previous=state.scope,values=[];
 try{for(const scope of ['model','main','draft']){state.scope=scope;values.push({label:({model:'MODEL 设备执行跨度',main:'Target forward 范围',draft:'Draft forward 范围'})[scope],value:rankTableStatistics(rankStepSamples(currentView('overview'),'duration_ns').filter(p=>ids.has(p.step.step_id))).stepMean});}state.scope='model';values.push({label:'Host execute → output',value:rankTableStatistics(rankStepSamples(currentView('overview'),'host_duration_ns').filter(p=>ids.has(p.step.step_id))).stepMean});}finally{state.scope=previous;}
 structureBars('overview-pipeline-averages',values);
}
'''

MEAN_TIMELINE_JS = FREE_TIMELINE_JS + '\n' + MEAN_TIMELINE_JS
