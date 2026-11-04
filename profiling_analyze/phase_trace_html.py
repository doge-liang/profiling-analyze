"""Interactive, rank-local phase traces over saved interval evidence."""

TRACE_CSS = r'''
.phase-trace-controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:14px 0;padding:12px;background:#f5f8fc;border-radius:8px}.phase-trace-controls label{display:flex;align-items:center;gap:7px}.phase-trace-controls input{width:140px}.phase-trace-legend{display:flex;gap:9px 16px;flex-wrap:wrap;font-size:12px;margin:12px 0}.phase-trace-legend span{display:inline-flex;align-items:center;gap:6px}.phase-trace-legend i{width:10px;height:10px;border-radius:2px;background:var(--phase-color)}.phase-trace-legend .missing{color:#8591a2}.phase-trace-legend .missing i{background:white;border:1px dashed #8591a2}.phase-trace-clock{margin:16px 0;border:1px solid #dce5ef;border-radius:8px;overflow:hidden}.phase-trace-clock h4{margin:0;padding:12px 16px;background:#f5f8fc}.phase-trace-clock .trace-origin{margin:0;padding:8px 16px;color:#61728a;font-size:12px;overflow-wrap:anywhere}.phase-trace-scroll{overflow:auto;max-height:620px}.phase-trace-clock svg{display:block;width:100%;min-width:1050px}.phase-trace-clock svg text{font:11px system-ui,sans-serif;fill:#53647b}.phase-trace-clock .trace-event{cursor:pointer}.phase-trace-clock .trace-event:hover{filter:brightness(.86)}#phase-trace-selection:empty{display:none}#phase-trace-selection{background:#f5f8fc;border-left:3px solid #2563eb;padding:12px;margin:12px 0;max-height:260px;overflow:auto}#phase-trace-selection pre{white-space:pre-wrap;overflow-wrap:anywhere}
.phase-trace-clock svg .trace-duration-label{font:600 11px system-ui,sans-serif;pointer-events:none}.phase-trace-clock svg .trace-duration-label.inside{fill:#fff}.phase-trace-clock svg .trace-duration-label.outside{fill:#24364f}.trace-duration-callout{cursor:pointer}.phase-trace-clock svg .trace-outside-label{fill:#728096;font-size:10px;pointer-events:none}
.trace-role-guide{cursor:pointer}.trace-role-guide:hover rect,.trace-role-guide:focus rect{fill-opacity:.3;stroke-width:2}.trace-role-guide text{pointer-events:none}
'''

TRACE_CONTROLS = r'''<p class="note">此处显示当前选中 Step 的实际阶段区间。图顶端按同步调用链定位 Target / Draft；点击模型区间查看其耗时和设备执行流。Host / NPU 各自计时，时钟未校准。</p>
<div id="phase-trace-context" class="note" role="status"></div><div id="phase-trace-legend" class="phase-trace-legend"></div>'''

TRACE_JS = r'''
const phaseTraceColors={tokenizer:'#9f6eb8',input_prepare:'#8b5cf6',dispatch:'#d97706',output_return:'#0891b2',detokenizer:'#b16c92',target:'#2563eb',draft:'#10a37f',sampling_verify:'#e45c78',free:'#ccd6e2',unclassified:'#94a3b8'};
let phaseTraceState={key:null,groups:[],rank:null,step:null};
let phaseTraceRange={context:null};
function pipelineRangeSteps(report,available){
 const start=$('phase-trace-start'),end=$('phase-trace-end');if(!start||!end)return available;
 const context=JSON.stringify([report.rank_id,available.map(s=>s.step_id)]),first=phaseTraceRange.context===null,changed=phaseTraceRange.context!==context;
 for(const [control,other]of [[start,end],[end,start]])if(!control.dataset.wired){control.dataset.wired='1';control.addEventListener('change',()=>{
  if(start.selectedIndex>end.selectedIndex)other.value=control.value;
  structurePipeline();persistSectionFilters();
 });}
 const options=available.map(s=>[s.step_id,sectionStepLabel(s.step_id)]);structureSelect(start.id,options);structureSelect(end.id,options);
 start.disabled=end.disabled=!available.length;
 if(changed){start.value=available[0]?.step_id||'';end.value=available.at(-1)?.step_id||'';
  if(first){restoreChapterChoice(start.id,'phaseStart');restoreChapterChoice(end.id,'phaseEnd');}
 }
 if(start.selectedIndex>end.selectedIndex)end.value=start.value;
 phaseTraceRange.context=context;
 return available.slice(start.selectedIndex,end.selectedIndex+1);
}
function traceUnion(intervals){const out=[];for(const [a,b]of [...intervals].sort((x,y)=>x[0]<y[0]?-1:x[0]>y[0]?1:0)){if(b<=a)continue;if(out.length&&a<=out.at(-1)[1])out.at(-1)[1]=b>out.at(-1)[1]?b:out.at(-1)[1];else out.push([a,b]);}return out;}
function traceComplement(a,b,intervals){let cursor=a;const out=[];for(const [x,y]of traceUnion(intervals)){if(y<=cursor||x>=b)continue;if(x>cursor)out.push([cursor,x<b?x:b]);cursor=y>cursor?y:cursor;}if(cursor<b)out.push([cursor,b]);return out;}
function tracePack(events){const lanes=[];for(const event of [...events].sort((a,b)=>a.a<b.a?-1:a.a>b.a?1:0)){let lane=lanes.find(l=>l.end<=event.a);if(!lane){lane={end:event.b,events:[]};lanes.push(lane);}lane.events.push(event);lane.end=event.b;}return lanes.map(l=>l.events);}
function traceDraftDisabled(report,sid){return obj(obj(D.test_conditions).speculation).enabled===false&&!array(obj(report.drilldown).steps).some(s=>s.step_id===sid&&s.scope==='draft'&&s.duration_ns!=null);}
function traceTimeScale(groups,zoom,pan){
 const spans=groups.filter(g=>g.start!=null&&g.end>g.start).map(g=>g.end-g.start);if(!spans.length)return null;
 const longest=spans.reduce((a,b)=>a>b?a:b),tick=Number(longest)/5,power=10**Math.floor(Math.log10(tick)),unit=[1,2,2.5,3,4,5,6,8,10].find(n=>n*power>=tick)*power;
 let extent=BigInt(Math.max(1,Math.ceil(unit*5)));if(extent<longest)extent=longest;
 const window=extent/BigInt(zoom)||1n,offset=BigInt(Math.round(Number(extent-window)*Math.max(0,Math.min(1,pan))));
 return {extent,window,offset};
}
function traceDuration(ns){const n=Number(ns);return n>=1000000?fmt(n/1000000,2)+' ms':n>=1000?fmt(n/1000,2)+' µs':fmt(n,2)+' ns';}
function traceDurationLabels(events,left,right,plotWidth){
 const slots=[],labels=[];
 for(const event of [...events].sort((a,b)=>a.a<b.a?-1:a.a>b.a?1:0)){
  if(event.b<=left||event.a>=right)continue;
  const a=event.a<left?left:event.a,b=event.b>right?right:event.b,x=Number(a-left)/Number(right-left)*plotWidth,w=Number(b-a)/Number(right-left)*plotWidth;
  const clipped=a!==event.a||b!==event.b,text=(clipped?'全段 ':'')+traceDuration(event.b-event.a),labelWidth=[...text].reduce((n,c)=>n+(c.charCodeAt(0)>255?11:7),14),inside=w>=labelWidth;
  const boxX=Math.max(0,Math.min(plotWidth-labelWidth,x+w/2-labelWidth/2));let level=-1;
  if(!inside){level=slots.findIndex(end=>end+8<=boxX);if(level<0){level=slots.length;slots.push(0);}slots[level]=boxX+labelWidth;}
  labels.push({event,x,w,text,labelWidth,inside,boxX,level});
 }
 return {labels,levels:slots.length};
}
function phaseTraceGroups(samples){
 const groups=new Map();
 for(const sample of samples){if(!['available','partial','measured'].includes(sample.status)||sample.duration_ns==null||['request','request_level'].includes(sample.scope)||['request','request_level'].includes(sample.measurement_level))continue;
  const clock=sample.side==='host'?'rank_local_host_raw':sample.clock_id;if(!clock)continue;
  const key=sample.side+':'+clock;if(!groups.has(key))groups.set(key,{side:sample.side,clock,events:[],windows:[],observed:new Set()});const group=groups.get(key);group.observed.add(sample.stage);
  if(sample.stage==='free'&&sample.status==='available'&&sample.window_start_ns!=null&&sample.window_end_ns!=null)group.windows.push([BigInt(sample.window_start_ns),BigInt(sample.window_end_ns)]);
  for(const interval of array(sample.intervals)){
   if(interval.start_ns==null||interval.end_ns==null||(interval.clock_id&&interval.clock_id!==clock))continue;
   const a=BigInt(interval.start_ns),b=BigInt(interval.end_ns);if(b<=a)continue;
   const track=sample.side==='host'?'P'+(interval.pid??'?')+' / T'+(interval.tid??'?'):sample.stage==='free'?'全 stream 补集':'Stream '+(interval.stream_id??'?');
   group.events.push({stage:sample.stage,track,a,b,source:interval,sample});
  }
 }
 for(const group of groups.values()){
  // A verified Free window is the complement of ALL exported tasks. Any
  // residual after subtracting displayed stages is observed, unclassified work.
  for(const [a,b]of traceUnion(group.windows))for(const [x,y]of traceComplement(a,b,group.events.map(e=>[e.a,e.b])))group.events.push({stage:'unclassified',track:'其他已观测活动',a:x,b:y,source:{start_ns:String(x),end_ns:String(y)},sample:{reason:'由已核验窗口扣除已展示阶段及 Free 得到；可能包含未分类或其他 Step 的任务，不作业务阶段归属。'}});
  const points=[...group.events.flatMap(e=>[e.a,e.b]),...group.windows.flat()];if(points.length){group.start=points.reduce((a,b)=>a<b?a:b);group.end=points.reduce((a,b)=>a>b?a:b);}
 }
 return [...groups.values()].sort((a,b)=>a.side===b.side?a.clock.localeCompare(b.clock):a.side==='host'?-1:1);
}
function attachTraceRoleGuides(report,ids,groups){
 const bindings=syncRoleBindings(report,new Set(ids));
 for(const binding of bindings)for(const side of ['host','npu']){
  const source=side==='host'?binding.anchor:binding.device,clock=side==='host'?'rank_local_host_raw':source.clock_id;
  let group=groups.find(g=>g.side===side&&g.clock===clock);
  if(!group){group={side,clock,events:[],windows:[],observed:new Set()};groups.push(group);}
  (group.guides||(group.guides=[])).push({a:BigInt(source.start_ns),b:BigInt(source.end_ns),step_id:binding.step_id,role:binding.role,binding});
 }
 for(const group of groups){
  const guides=group.guides||[],stepSpans=[];
  for(const sid of ids){const pair=guides.filter(g=>g.step_id===sid);if(pair.length!==2)continue;
   stepSpans.push({step_id:sid,role:'model',a:pair.reduce((a,g)=>g.a<a?g.a:a,pair[0].a),b:pair.reduce((b,g)=>g.b>b?g.b:b,pair[0].b),bindings:pair.map(g=>g.binding)});
  }
  group.guideRows=[];
  for(const [role,events]of [['model',stepSpans],['main',guides.filter(g=>g.role==='main')],['draft',guides.filter(g=>g.role==='draft')]]){
   const label=role==='model'?(group.side==='host'?'Step · 同步对范围':'Step · 模型设备范围'):(role==='main'?'Target':'Draft')+(group.side==='host'?' · 同步调用':' · 模型区间');
   tracePack(events).forEach((events,i)=>group.guideRows.push({label:label+(i?' / '+(i+1):''),events}));
  }
  for(const guide of guides){if(group.start==null||guide.a<group.start)group.start=guide.a;if(group.end==null||guide.b>group.end)group.end=guide.b;}
 }
 groups.sort((a,b)=>a.side===b.side?a.clock.localeCompare(b.clock):a.side==='host'?-1:1);
 return bindings;
}
function drawTraceRoleGuides(s,group,scale,top,labelWidth,plotWidth){
 const position=t=>labelWidth+Number(t-group.start)/Number(scale.extent)*plotWidth;
 for(const [index,row]of (group.guideRows||[]).entries()){
  const y=top+index*32;shape(s,'text',{x:10,y:y+14},row.label);
  for(const guide of row.events){const x=position(guide.a),w=position(guide.b)-x,role=({main:'Target',draft:'Draft',model:'Target + Draft'})[guide.role],label=syncStepLabel(guide.step_id),color=guide.role==='model'?'#52667f':phaseTraceColors[guide.role==='main'?'target':'draft'];
   const title=label+' · '+role+' · '+(group.side==='host'?'Host 同步定位':'NPU 模型区间')+'；点击查看此 Step / 模型明细';
   const g=shape(s,'g',{class:'trace-role-guide','data-step-id':guide.step_id,'data-model-role':guide.role,'data-side':group.side,'data-start-ns':String(guide.a),'data-end-ns':String(guide.b),'data-sync-event-id':guide.binding?.anchor.source_event_id||'',tabindex:0,role:'button','aria-label':title});
   shape(g,'title',{},title+'\n'+String(guide.a)+' → '+String(guide.b)+' ns');
   shape(g,'rect',{x,y,width:w,height:21,rx:2,fill:color,'fill-opacity':.12,stroke:color,'stroke-width':1});
   const short=label.replace(/^Step /,''),shown=w>85?label:w>24?short:w>11&&guide.role!=='model'?(guide.role==='main'?'T':'D'):'';
   if(shown)shape(g,'text',{x:x+w/2,y:y+14,'text-anchor':'middle'},shown);
   const choose=()=>chooseSyncRole(phaseTraceState.rank,guide.step_id,guide.role);g.addEventListener('click',choose);g.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();choose();}});
  }
 }
}
function renderPipelineTrace(report,selected){
 const ids=selected.map(s=>s.step_id),included=new Set(ids),label=ids.length===1?ids[0]:ids.length?ids[0]+' → '+ids.at(-1):'',key=JSON.stringify([report.rank_id,ids]);if(phaseTraceState.key!==key)reset('phase-trace-selection');
 const bundle=obj(supplementaryFor(report.rank_id)),records=Array.isArray(bundle.phase_samples)?bundle.phase_samples:array(obj(report.drilldown).phase_samples),samples=records.filter(s=>included.has(s.step_id));
 phaseTraceState={key,rank:report.rank_id,step:label,stepIds:ids,groups:phaseTraceGroups(samples),draftDisabled:ids.length>0&&ids.every(sid=>traceDraftDisabled(report,sid))};
 const bindings=attachTraceRoleGuides(report,ids,phaseTraceState.groups);
 $('phase-trace-context').textContent=ids.length?'Rank '+report.rank_id+' · '+label+'。实际阶段时间线与下方明细使用当前选中的 Step；总览的跨 Rank 平均示意独立统计。':'当前筛选范围没有可展示的 Step。';
 if(ids.length)$('phase-trace-context').textContent+=' 已接入 '+bindings.length+' 个 Step / 模型关联；图顶端的区间用于定位，不额外计入阶段耗时。';
 const legend=reset('phase-trace-legend');for(const def of stageOverviewCatalog){const present=phaseTraceState.groups.some(g=>g.side===def[3]&&g.observed.has(def[4])),na=def[4]==='draft'&&!present&&phaseTraceState.draftDisabled;const item=create('span',undefined,present?'':na?'na':'missing');item.dataset.stage=def[3]+':'+def[4];item.style.setProperty('--phase-color',phaseTraceColors[def[4]]);item.append(create('i'),create('span',(def[3]==='host'?'Host ':'NPU ')+def[1]+(present?'':na?'（未启用）':'（未测量）')));legend.append(item);}
 drawPipelineTrace();
}
function npuPhaseSummary(group){
 const definitions=stageOverviewCatalog.filter(d=>d[3]==='npu').map(d=>({stage:d[4],label:d[1]}));
 if(group.events.some(e=>e.stage==='unclassified'))definitions.push({stage:'unclassified',label:'其他已观测活动'});
 return definitions.map(def=>{const events=group.events.filter(e=>e.stage===def.stage),intervals=traceUnion(events.map(e=>[e.a,e.b])),observed=events.length>0||group.observed.has(def.stage);
  return {...def,intervals,duration:observed?intervals.reduce((total,[a,b])=>total+b-a,0n):null,intervalCount:intervals.length,memberCount:events.length};
 }).sort((a,b)=>{const tail=s=>['free','unclassified'].includes(s)?1:0;if(tail(a.stage)!==tail(b.stage))return tail(a.stage)-tail(b.stage);const x=a.intervals[0]?.[0],y=b.intervals[0]?.[0];return x==null?(y==null?0:1):y==null?-1:x<y?-1:x>y?1:0;});
}
function drawNPUSummary(panel,group,scale){
 panel.append(create('h4','NPU · 阶段汇总 Tracing'));
 if(group.start==null||group.end<=group.start){empty(panel,'当前范围缺少阶段区间。');return;}
 const rows=npuPhaseSummary(group),width=1240,labelWidth=285,plotWidth=930,guideHeight=(group.guideRows||[]).length*32,top=42+guideHeight,rowHeight=68,height=top+rows.length*rowHeight+12;
 const caption=create('p','本侧原点 '+group.start+' ns · 设备观测跨度 '+traceDuration(group.end-group.start)+'；每个阶段一行，横轴表示相对本侧原点的时间。','trace-origin');caption.title='原始时钟标识：'+group.clock;panel.append(caption);
 const scroll=create('div',undefined,'phase-trace-scroll');panel.append(scroll);const s=svg(scroll,width,height,'NPU 阶段汇总 Tracing '+phaseTraceState.step);s.dataset.chart='npu-stage-tracing';s.dataset.axisExtent=String(scale.extent);s.dataset.windowStart=String(group.start);s.dataset.windowEnd=String(group.start+scale.extent);s.dataset.relativeStart='0';s.dataset.relativeEnd=String(scale.extent);
 for(let tick=0;tick<=5;tick++){const x=labelWidth+plotWidth*tick/5;shape(s,'line',{x1:x,y1:top-8,x2:x,y2:height-12,stroke:'#dce5ef','stroke-dasharray':'3 3'});shape(s,'text',{x,y:18,'text-anchor':tick===5?'end':'start'},fmt(Number(scale.extent)/1e6*tick/5,3)+' ms');}
 shape(s,'text',{x:labelWidth-15,y:18,'text-anchor':'end'},'阶段活动时间');
 const position=t=>labelWidth+Number(t-group.start)/Number(scale.extent)*plotWidth;
 drawTraceRoleGuides(s,group,scale,38,labelWidth,plotWidth);
 if(group.end<group.start+scale.extent){const x=position(group.end),w=labelWidth+plotWidth-x;shape(s,'rect',{x,y:top-8,width:w,height:height-top-4,fill:'#e8edf3',class:'trace-outside-observation'});if(w>75)shape(s,'text',{x:x+w/2,y:height-1,'text-anchor':'middle',class:'trace-outside-label'},'观测范围外');}
 for(const [index,row]of rows.entries()){
  const y=top+index*rowHeight;shape(s,'text',{x:12,y:y+17},row.label);
  shape(s,'line',{x1:12,y1:y+rowHeight-10,x2:width-15,y2:y+rowHeight-10,stroke:'#edf1f6'});
  const value=row.duration===null?(row.stage==='draft'&&phaseTraceState.draftDisabled?'未启用':'未测量'):traceDuration(row.duration);
  shape(s,'text',{x:labelWidth-15,y:y+17,'text-anchor':'end',class:'npu-summary-duration','data-stage':row.stage,'data-duration-ns':row.duration===null?'':String(row.duration)},value);
  if(row.duration===null||row.duration===0n)continue;
  const start=row.intervals[0][0],end=row.intervals.at(-1)[1];
  if(row.intervalCount>1&&!['free','unclassified'].includes(row.stage))shape(s,'rect',{x:position(start),y:y-2,width:position(end)-position(start),height:28,fill:'none',stroke:phaseTraceColors[row.stage],'stroke-opacity':.4,'stroke-dasharray':'3 3',class:'npu-stage-envelope'});
  const path=row.intervals.map(([a,b])=>'M '+position(a)+' '+y+' H '+position(b)+' V '+(y+24)+' H '+position(a)+' Z').join(' ');
  const bar=shape(s,'path',{d:path,fill:phaseTraceColors[row.stage],class:'npu-stage-trace','data-stage':row.stage,'data-duration-ns':String(row.duration),'data-start-ns':String(start),'data-end-ns':String(end),'data-interval-count':row.intervalCount,tabindex:0,role:'button','aria-label':row.label+' '+value});
  shape(bar,'title',{},row.label+' · 活动时间 '+value+'；相对起止 '+traceDuration(start-group.start)+' → '+traceDuration(end-group.start));
  const show=()=>{const detail=reset('phase-trace-selection');detail.append(create('strong','NPU · '+row.label+' · '+value));pre(detail,{rank:phaseTraceState.rank,step_ids:phaseTraceState.stepIds,clock:group.clock,start_ns:String(start),end_ns:String(end),span_ns:String(end-start),duration_ns:String(row.duration),merged_interval_count:row.intervalCount,source_interval_count:row.memberCount,formula:'同一设备时钟内，所选 Step 本阶段全部 stream 区间的并集；图中保留各合并区间原始位置及中间间隙。活动时间不包含间隙，跨阶段重叠不相加为整轮耗时。'});};
  bar.addEventListener('click',show);bar.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show();}});
  const longest=row.intervals.reduce((best,interval)=>interval[1]-interval[0]>best[1]-best[0]?interval:best),anchor=(position(longest[0])+position(longest[1]))/2;
  const label=(row.intervalCount>1?'合计 ':'')+value,labelSize=[...label].reduce((n,c)=>n+(c.charCodeAt(0)>255?11:7),14),inside=position(longest[1])-position(longest[0])>=labelSize;
  const attrs={'data-stage':row.stage,'data-duration-ns':String(row.duration),'data-duration-kind':'stage_union_total'};
  if(inside){const t=shape(s,'text',{x:anchor,y:y+16,'text-anchor':'middle',class:'trace-duration-label inside npu-stage-duration-label',...attrs},label);if(['free','unclassified'].includes(row.stage))t.style.fill='#24364f';}
  else{const bx=Math.max(labelWidth,Math.min(labelWidth+plotWidth-labelSize,anchor-labelSize/2)),by=y+32,g=shape(s,'g',{'pointer-events':'none',class:'npu-duration-callout'});
   shape(g,'path',{d:'M '+anchor+' '+(y+24)+' V '+(by-3)+' H '+(bx+labelSize/2)+' V '+by,fill:'none',stroke:phaseTraceColors[row.stage],'stroke-width':1});
   shape(g,'rect',{x:bx,y:by,width:labelSize,height:18,rx:3,fill:'#fff',stroke:'#c7d3e1'});
   shape(g,'text',{x:bx+labelSize/2,y:by+12,'text-anchor':'middle',class:'trace-duration-label outside npu-stage-duration-label',...attrs},label);
  }
 }
 note(panel,'图内活动时间对所选范围的重叠区间去重；下方耗时表逐 Step 统计后累计，存在跨 Step 重叠时两者可不同。实色区间保留真实起止位置，虚线框内空白仍为间隙。Free 只使用所选 Step 已核验任务窗口内的补集，轮间及轴尾空白不自动计入 Free。');
}
function drawPipelineTrace(){
 const root=reset('pipeline-phases');
 if(!phaseTraceState.groups.length){empty(root,'当前范围缺少可绘制的阶段起止区间。');return;}
 const scale=traceTimeScale(phaseTraceState.groups,1,0);
 for(const group of phaseTraceState.groups){
  const panel=create('div',undefined,'phase-trace-clock');panel.dataset.clock=group.clock;panel.dataset.side=group.side;root.append(panel);
  if(group.side==='npu'){drawNPUSummary(panel,group,scale);continue;}
  panel.append(create('h4',(group.side==='host'?'Host · 各线程':'NPU · 各 stream')+' — 统一相对时间刻度'));
  if(group.start==null||group.end<=group.start){empty(panel,'没有非零实测区间。');continue;}
  const {window,offset}=scale,left=group.start+offset,right=left+window;
  const origin=create('p','本侧原点 '+group.start+' ns · 统一坐标 '+ms(Number(offset))+' → '+ms(Number(offset+window))+' · 本侧观测跨度 '+ms(Number(group.end-group.start))+'；Host / NPU 未校准','trace-origin');origin.title='原始时钟标识：'+group.clock;panel.append(origin);
  const tracks=[];for(const def of stageOverviewCatalog.filter(d=>d[3]===group.side)){const events=group.events.filter(e=>e.stage===def[4]),names=[...new Set(events.map(e=>e.track))].sort();if(!names.length)tracks.push({stage:def[4],label:def[1],events:[],missing:!group.observed.has(def[4])});else for(const name of names){const lanes=tracePack(events.filter(e=>e.track===name));lanes.forEach((events,i)=>tracks.push({stage:def[4],label:def[1]+' · '+name+(lanes.length>1?' / '+(i+1):''),events}));}}
  const other=group.events.filter(e=>e.stage==='unclassified');if(other.length)tracks.push({stage:'unclassified',label:'其他已观测活动',events:other});
  const scroll=create('div',undefined,'phase-trace-scroll');panel.append(scroll);const width=1240,labelWidth=285,plotWidth=930,top=37+(group.guideRows||[]).length*32;
  let bottom=top;for(const track of tracks){track.y=bottom;track.annotations=group.side==='host'?traceDurationLabels(track.events,left,right,plotWidth):{labels:[],levels:0};track.height=group.side==='host'&&track.events.length?Math.max(50,27+track.annotations.levels*23):27;bottom+=track.height;}
  const height=bottom+25,s=svg(scroll,width,height,'Tracing '+group.side+' '+phaseTraceState.step);
  s.dataset.windowStart=String(left);s.dataset.windowEnd=String(right);s.dataset.relativeStart=String(offset);s.dataset.relativeEnd=String(offset+window);s.dataset.axisExtent=String(scale.extent);
  drawTraceRoleGuides(s,group,scale,33,labelWidth,plotWidth);
  const digits=2;
  for(let tick=0;tick<=5;tick++){const x=labelWidth+plotWidth*tick/5;shape(s,'line',{x1:x,y1:top-8,x2:x,y2:height-12,stroke:'#dce5ef','stroke-dasharray':'3 3'});shape(s,'text',{x,y:18,'text-anchor':tick===5?'end':'start'},(Number(offset)/1e6+Number(window)/1e6*tick/5).toFixed(digits)+' ms');}
  if(right>group.end){const start=group.end>left?group.end:left,x=labelWidth+Number(start-left)/Number(window)*plotWidth,w=Number(right-start)/Number(window)*plotWidth;shape(s,'rect',{x,y:top-8,width:w,height:height-top,fill:'#e8edf3',class:'trace-outside-observation'});if(w>75)shape(s,'text',{x:x+w/2,y:height-4,'text-anchor':'middle',class:'trace-outside-label'},'观测范围外');}
  tracks.forEach((track,i)=>{const y=track.y;shape(s,'rect',{x:0,y:y-4,width,height:track.height,fill:i%2?'#f7f9fc':'#fff',opacity:.55});shape(s,'text',{x:10,y:y+12},track.label);shape(s,'line',{x1:labelWidth,y1:y+track.height-5,x2:labelWidth+plotWidth,y2:y+track.height-5,stroke:'#edf1f6'});
   if(!track.events.length){shape(s,'text',{x:labelWidth+10,y:y+12,fill:'#8492a6'},track.stage==='draft'&&phaseTraceState.draftDisabled?'未启用':track.missing?'未测量':'无已记录区间');return;}
   const leaders=shape(s,'g',{'pointer-events':'none'});
   for(const event of track.events){if(event.b<=left||event.a>=right)continue;const a=event.a<left?left:event.a,b=event.b>right?right:event.b,x=labelWidth+Number(a-left)/Number(window)*plotWidth,w=Number(b-a)/Number(window)*plotWidth;
    const rect=shape(s,'rect',{x,y,width:w,height:18,rx:1.5,fill:phaseTraceColors[event.stage]||'#94a3b8',class:'trace-event','data-trace-stage':event.stage,'data-step-id':event.sample.step_id||'','data-start-ns':String(event.a),'data-end-ns':String(event.b),tabindex:0,role:'button'});
    const title=track.label+' · '+(event.sample.step_id||'')+' · '+ms(Number(event.b-event.a))+'\n'+String(event.a)+' → '+String(event.b)+' ns';rect.setAttribute('aria-label',title);shape(rect,'title',{},title);
    const show=()=>{const detail=reset('phase-trace-selection');detail.append(create('strong',track.label+' · '+ms(Number(event.b-event.a))));pre(detail,{rank:phaseTraceState.rank,step:event.sample.step_id,step_ids:phaseTraceState.stepIds,side:group.side,clock:group.clock,start_ns:String(event.a),end_ns:String(event.b),duration_ns:Number(event.b-event.a),source:event.source,stage_sources:event.sample.source_event_ids,reason:event.sample.reason});};rect.addEventListener('click',show);rect.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show();}});
    const annotation=track.annotations.labels.find(a=>a.event===event);
    if(annotation){const attrs={'data-duration-ns':String(event.b-event.a),'data-start-ns':String(event.a),'data-end-ns':String(event.b)};
     if(annotation.inside)shape(s,'text',{x:x+w/2,y:y+12,'text-anchor':'middle',class:'trace-duration-label inside',...attrs},annotation.text);
     else{const bx=labelWidth+annotation.boxX,by=y+25+annotation.level*23,g=shape(s,'g',{class:'trace-duration-callout',tabindex:0,role:'button','aria-label':title});shape(leaders,'path',{d:'M '+(x+w/2)+' '+(y+18)+' V '+(by-3)+' H '+(bx+annotation.labelWidth/2)+' V '+by,fill:'none',stroke:phaseTraceColors[event.stage]||'#64748b','stroke-width':1});shape(g,'rect',{x:bx,y:by,width:annotation.labelWidth,height:18,rx:3,fill:'#fff',stroke:'#c7d3e1'});shape(g,'text',{x:bx+annotation.labelWidth/2,y:by+12,'text-anchor':'middle',class:'trace-duration-label outside',...attrs},annotation.text);g.addEventListener('click',show);g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show();}});}
    }
   }
  });
  note(panel,group.side==='host'?'标注为各区间完整耗时。空白不代表 Host 空闲，轴尾阴影表示观测范围外。':'浅灰 Free 采用已核验的导出任务口径；其他已观测活动单列。统一坐标的轴尾阴影表示观测范围外，不计入 Free。');
 }
}
'''
