"""NPU average activity/Free decomposition by observed device phase position."""

FREE_TIMELINE_JS = r'''
const overviewNpuPositions=[['before_target','输入准备 / Target 前'],['inside_target','Target 执行范围'],['target_to_sampling','Target 后 / 采样前'],['inside_sampling','Sampling / Verify'],['sampling_to_draft','Draft 准备 / Draft 前'],['inside_draft','Draft 执行范围'],['after_draft','Draft 后 / 本轮收尾']];
const overviewNpuKinds=['input_prepare','target','sampling_verify','draft','unclassified','overlap','free'];
const overviewNpuKindLabels={input_prepare:'Input Prepare',target:'Target',sampling_verify:'Sampling/Verify',draft:'Draft',unclassified:'其他已观测活动',overlap:'阶段重叠活动',free:'Free'};
const overviewNpuSplitCache=new Map();
function overviewSplitNpuSample(samples){
 const usable=s=>s.side==='npu'&&['available','partial','measured'].includes(s.status)&&s.duration_ns!=null&&!['request','request_level'].includes(s.scope)&&!['request','request_level'].includes(s.measurement_level);
 const list=samples.filter(usable),free=list.filter(s=>s.stage==='free');
 if(free.length!==1||free[0].status!=='available')return {reason:'缺少唯一、已核验的 Free 记录'};
 const f=free[0];if(!f.clock_id||f.window_start_ns==null||f.window_end_ns==null)return {reason:'缺少设备窗口或时钟'};
 try{
  const start=BigInt(f.window_start_ns),end=BigInt(f.window_end_ns);if(end<=start)return {reason:'设备窗口无效'};
  const intervals=new Map(),targetSampling=[];
  for(const s of list){if(!['input_prepare','target','sampling_verify','draft','free'].includes(s.stage))continue;
   if(s.clock_id!==f.clock_id)return {reason:'阶段与 Free 时钟不一致'};
   const ints=intervals.get(s.stage)||[];
   for(const i of array(s.intervals)){if(i.start_ns==null||i.end_ns==null||(i.clock_id&&i.clock_id!==f.clock_id))return {reason:'阶段区间或时钟缺失'};const a=BigInt(i.start_ns),b=BigInt(i.end_ns);if(b<a)return {reason:'阶段区间倒置'};if(b>a&&(a<start||b>end))return {reason:'阶段区间超出设备窗口'};if(b>a){ints.push([a,b]);if(s.stage==='sampling_verify'&&i.model_role!=='draft')targetSampling.push([a,b]);}}
   intervals.set(s.stage,ints);
  }
  for(const [kind,ints]of intervals)intervals.set(kind,overviewTraceUnion(ints));
  const cuts=[start];for(const kind of ['target','sampling_verify','draft']){const ints=kind==='sampling_verify'?overviewTraceUnion(targetSampling):intervals.get(kind)||[];if(!ints.length)return {reason:'缺少 '+overviewNpuKindLabels[kind]+' 设备边界'};cuts.push(ints[0][0],ints.at(-1)[1]);}cuts.push(end);
  if(cuts.some((x,i)=>i&&x<cuts[i-1]))return {reason:'阶段顺序重叠或不支持，保留原阶段总量'};
  const freeTotal=(intervals.get('free')||[]).reduce((n,[a,b])=>n+b-a,0n);if(Number(freeTotal)!==Number(f.duration_ns))return {reason:'Free 区间与统计值不一致'};
  const changes=new Map(),mark=(t,k,n)=>{if(!changes.has(t))changes.set(t,[]);if(k)changes.get(t).push([k,n]);};
  cuts.forEach(t=>mark(t));for(const [kind,ints]of intervals)for(const [a,b]of ints){mark(a,kind,1);mark(b,kind,-1);}
  const times=[...changes.keys()].sort((a,b)=>a<b?-1:a>b?1:0),active=new Map(),rows=overviewNpuPositions.map(([key,label],i)=>({key,label,span_ns:Number(cuts[i+1]-cuts[i]),parts:Object.fromEntries(overviewNpuKinds.map(k=>[k,0]))}));
  let position=0;
  for(let i=0;i<times.length-1;i++){const a=times[i],b=times[i+1];for(const [kind,n]of changes.get(a))active.set(kind,(active.get(kind)||0)+n);if(b<=a)continue;
   while(position<6&&a>=cuts[position+1])position++;
   const kinds=[...active.keys()].filter(k=>k!=='free'&&active.get(k)>0),isFree=(active.get('free')||0)>0;
   if(isFree&&kinds.length)return {reason:'Free 与阶段活动相交'};
   const kind=isFree?'free':kinds.length>1?'overlap':kinds[0]||'unclassified';rows[position].parts[kind]+=Number(b-a);
  }
  if(rows.some(r=>Object.values(r.parts).reduce((a,b)=>a+b,0)!==r.span_ns))return {reason:'阶段位置分解未守恒'};
  return {rows,window_ns:Number(end-start),free_ns:Number(freeTotal),clock:f.clock_id};
 }catch(e){return {reason:'设备边界无法解析'};}
}
function overviewMeanNpuSplit(selected){
 const data=rankOverviewData(),groups=new Map(array(data.aligned_steps).map(g=>[g.step_id,g])),valid=[],excluded=[];
 for(const rank of array(data.rank_ids)){const report=stageRankReport(rank),bundle=obj(supplementaryFor(rank)),all=Array.isArray(bundle.phase_samples)?bundle.phase_samples:array(obj(obj(report).drilldown).phase_samples),byStep=new Map();for(const s of all){if(!byStep.has(s.step_id))byStep.set(s.step_id,[]);byStep.get(s.step_id).push(s);}
  const samples=[];let reason=null;for(const step of selected){const sid=obj(groups.get(step.step_id)?.rank_steps)[rank],key=JSON.stringify([rank,sid]);if(!sid){reason='缺少共同 Step 映射';break;}
   if(!overviewNpuSplitCache.has(key))overviewNpuSplitCache.set(key,overviewSplitNpuSample(byStep.get(sid)||[]));const sample=overviewNpuSplitCache.get(key);if(!sample.rows){reason=sid+'：'+sample.reason;break;}samples.push(sample);
  }if(reason)excluded.push({rank,reason});else if(samples.length===selected.length&&samples.length)valid.push({rank,samples});
 }
 if(!valid.length)return {available:false,excluded};
 const count=valid.length*selected.length,rows=overviewNpuPositions.map(([key,label],i)=>({key,label,span_ns:0,parts:Object.fromEntries(overviewNpuKinds.map(k=>[k,0]))}));
 for(const {samples}of valid)for(const sample of samples)sample.rows.forEach((r,i)=>{rows[i].span_ns+=r.span_ns;for(const k of overviewNpuKinds)rows[i].parts[k]+=r.parts[k];});
 for(const row of rows){row.span_ns/=count;for(const k of overviewNpuKinds)row.parts[k]/=count;}
 return {available:true,rows,rank_ids:valid.map(r=>r.rank),step_count:selected.length,sample_count:count,excluded};
}
function overviewNpuTracingRows(split){
 const positions={before_target:'Target 前',inside_target:'Target 内部',target_to_sampling:'采样前',inside_sampling:'采样内部',sampling_to_draft:'Draft 前',inside_draft:'Draft 内部',after_draft:'本轮收尾'};
 let cursor=0;const rows=[];
 for(const group of split.rows){const groupStart=cursor,order=group.key==='inside_draft'?['input_prepare','target','draft','sampling_verify','unclassified','overlap','free']:overviewNpuKinds;for(const kind of order){const duration=group.parts[kind];if(duration<=0)continue;
  const name=({free:'Free',unclassified:'其他活动',overlap:'重叠活动'})[kind]||overviewNpuKindLabels[kind],label=['target','draft','sampling_verify'].includes(kind)?name:name+' · '+positions[group.key];
  rows.push({position:group.key,kind,label,duration,start:cursor,end:cursor+duration,groupStart,group});cursor+=duration;
 }}return rows;
}
function overviewNpuTracingLanes(split){
 const segments=overviewNpuTracingRows(split);
 return overviewNpuKinds.map(kind=>({kind,label:overviewNpuKindLabels[kind],segments:segments.filter(s=>s.kind===kind)})).filter(l=>l.segments.length).map(l=>({...l,duration:l.segments.reduce((n,s)=>n+s.duration,0)}));
}
function overviewDrawNpuSplit(root,split){
 const panel=create('div',undefined,'phase-trace-clock');panel.dataset.side='npu';root.append(panel);panel.append(create('h4','NPU · 推理阶段与 Free 分解'));
 const total=split.rows.reduce((n,r)=>n+r.span_ns,0),free=split.rows.reduce((n,r)=>n+r.parts.free,0);
 note(panel,split.rank_ids.length+' 个有效 Rank × '+split.step_count+' 个共同 Step · 平均观测窗口 '+overviewTraceDuration(total)+' · Free 合计 '+overviewTraceDuration(free)+'。每个阶段一行，Free 在同一行分段显示，与上方阶段共用横轴。横轴为均值分解的累计位置，用于示意阶段关系，不是某一轮的实测时间戳。','trace-origin');
 const colors={...overviewPhaseTraceColors,free:'#d66051',overlap:'#b38b34'},legend=create('div',undefined,'phase-trace-legend');for(const k of overviewNpuKinds){if(!split.rows.some(r=>r.parts[k]>0))continue;const item=create('span');item.style.setProperty('--phase-color',colors[k]);item.append(create('i'),create('span',overviewNpuKindLabels[k]));legend.append(item);}panel.append(legend);
 const lanes=overviewNpuTracingLanes(split),scroll=create('div',undefined,'phase-trace-scroll');scroll.style.maxHeight='none';panel.append(scroll);const width=1240,left=285,plot=930,top=42,extent=Number(overviewTraceTimeScale([{start:0n,end:BigInt(Math.ceil(total))}],1,0).extent);
 let bottom=top;for(const lane of lanes){lane.y=bottom;lane.annotations=overviewTraceDurationLabels(lane.segments.map(segment=>({a:segment.start,b:segment.end,segment})),0,extent,plot);lane.height=Math.max(64,35+lane.annotations.levels*23);bottom+=lane.height;}const height=bottom+18,chart=svg(scroll,width,height,'NPU 阶段与单行分段 Free Tracing');
 chart.dataset.chart='npu-phase-free-breakdown';chart.dataset.side='npu';chart.dataset.freeMeanNs=free;chart.dataset.windowMeanNs=total;chart.dataset.validRanks=split.rank_ids.length;chart.dataset.samples=split.sample_count;
 chart.dataset.layout='tracing';chart.dataset.axisKind='cumulative-mean-decomposition';
 for(let tick=0;tick<=5;tick++){const x=left+plot*tick/5;shape(chart,'line',{x1:x,y1:top-8,x2:x,y2:height-16,stroke:'#dce5ef','stroke-dasharray':'3 3'});shape(chart,'text',{x,y:18,'text-anchor':tick===5?'end':tick===0?'start':'middle'},fmt(extent/1e6*tick/5,2)+' ms');}
 shape(chart,'text',{x:left-15,y:18,'text-anchor':'end'},'平均耗时');
 for(const lane of lanes){const y=lane.y,color=colors[lane.kind],track=shape(chart,'g',{class:'npu-tracing-lane','data-kind':lane.kind,'data-duration-ns':lane.duration});
  shape(track,'text',{x:12,y:y+17},lane.label);shape(track,'text',{x:left-15,y:y+17,'text-anchor':'end',class:'npu-lane-duration','data-kind':lane.kind,'data-duration-ns':lane.duration},overviewTraceDuration(lane.duration));
  shape(track,'line',{x1:12,y1:y+lane.height-10,x2:width-15,y2:y+lane.height-10,stroke:'#edf1f6'});
  const positionKey={target:'inside_target',draft:'inside_draft',sampling_verify:'inside_sampling'}[lane.kind];
  if(positionKey){const segment=lane.segments.find(s=>s.position===positionKey);if(segment){const a=segment.groupStart,b=a+segment.group.span_ns;shape(track,'rect',{x:left+a/extent*plot,y:y-3,width:(b-a)/extent*plot,height:30,fill:'none',stroke:color,'stroke-dasharray':'4 3','stroke-opacity':.45,class:'npu-stage-position-envelope','data-position':positionKey});}}
  for(const annotation of lane.annotations.labels){const row=annotation.event.segment,n=row.duration,label=overviewTraceDuration(n),x=left+row.start/extent*plot,w=n/extent*plot;
   const bar=shape(track,'rect',{x,y,width:w,height:24,rx:1.5,fill:color,class:'npu-phase-free-part','data-position':row.position,'data-kind':row.kind,'data-duration-ns':n,'data-mean-start-ns':row.start,'data-mean-end-ns':row.end,'data-layout':'tracing',tabindex:0,role:'button','aria-label':row.label+' · 平均 '+label});shape(bar,'title',{},row.label+' · 平均 '+label+'；均值累计位置 '+overviewTraceDuration(row.start)+' → '+overviewTraceDuration(row.end));
   const show=()=>{const p=reset('overview-phase-trace-selection');p.append(create('strong',row.label+' · '+label));table(p,['所属位置','平均耗时'],[[row.group.label,label]]);note(p,'分母：'+split.rank_ids.length+' 个完整覆盖所选范围的 Rank × '+split.step_count+' 个 Step。此分段汇总该位置的零散活动，不表示某次连续区间。模型行虚线框包含该阶段内部的 Free；真实逐段起止见 Rank / Step 分析。');};bar.addEventListener('click',show);bar.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show();}});
   if(annotation.inside)shape(track,'text',{x:x+w/2,y:y+16,'text-anchor':'middle',class:'trace-duration-label inside'},label);
   else{const bx=left+annotation.boxX,by=y+29+annotation.level*23,g=shape(track,'g',{'pointer-events':'none',class:'npu-tracing-callout'});shape(g,'path',{d:'M '+(x+w/2)+' '+(y+24)+' V '+(by-3)+' H '+(bx+annotation.labelWidth/2)+' V '+by,fill:'none',stroke:color,'stroke-width':1});shape(g,'rect',{x:bx,y:by,width:annotation.labelWidth,height:18,rx:3,fill:'#fff',stroke:'#c7d3e1'});shape(g,'text',{x:bx+annotation.labelWidth/2,y:by+12,'text-anchor':'middle',class:'trace-duration-label outside'},label);}
  }
 }
 note(panel,'Free 只占一行，分段对应 Target 前、Target 内部、Target 采样前后、Draft 内部和收尾等位置；悬停或点击查看归属。采样行包含已关联的 Target 与 Draft 采样，位置分界使用 Target 采样边界。虚线框表示模型阶段范围，包含内部 Free。每个位置内的零散区间合并示意，不表示空闲全部发生在阶段末尾。窗口外的轮间空闲不计入。');
 if(split.excluded.length)note(panel,'未参与此图的 Rank：'+split.excluded.map(x=>x.rank+'（'+x.reason+'）').join('；'));
}
'''
