"""SVG mean-period schematic; detailed records remain actual-cycle drilldowns."""
MEAN_TRACE_CSS=r'''
.device-report #overviewStageChart svg{min-width:0}.device-report #overviewStageChart{overflow:visible}
.device-report .mean-trace-toolbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:10px 0}
.device-report .mean-trace-badge{padding:4px 9px;background:#fff4dc;color:#805600;border-radius:5px;font-size:12px}
.device-report .mean-trace-detail{font-size:12px;color:var(--muted);margin:8px 0;line-height:1.7}
.device-report #overviewStageChart [data-mean-cell]{cursor:pointer}.device-report #overviewStageChart [data-mean-cell]:focus{outline:2px solid #192c45}
.device-report #overviewStageChart .mean-envelope{pointer-events:none}.device-report .mean-trace-evidence{background:none;border:0;color:var(--blue);text-decoration:underline;font:inherit;cursor:pointer;padding:0}
'''

MEAN_TRACE_JS=r'''
let overviewMeanTrace=null;
function meanTraceDuration(n){return (n/1e6).toFixed(n>0&&n<1000?4:n>0&&n<10000?3:2)+' ms';}
function meanTraceSummary(records,definitions){
 const n=records.length,eligible=records.filter(r=>r.mean_trace?.available),required=['target','draft','sampling','input','free'];
 const bad=records.find(r=>!r.mean_trace?.available),reason=bad?(bad.mean_trace?.reason||'缺少阶段时间线证据'):null;
 const missing=records.some(r=>required.some(k=>r.metrics[k]==null));
 if(!n||eligible.length!==n||missing)return {available:false,sample_count:n,eligible_count:eligible.length,reason:reason||(missing?'当前阶段未覆盖全部所选样本':'当前范围没有周期样本')};
 const buckets=new Map();
 for(const r of records)for(const [region,mask,gap,duration,moment]of r.mean_trace.cells){
  const key=[region,mask,gap].join(':'),b=buckets.get(key)||{region,mask,gap,sum_ns:0,position_mass:0,count:0,max_sample:null};
  b.sum_ns+=duration;b.position_mass+=moment;b.count++;
  if(!b.max_sample||duration>b.max_sample.value)b.max_sample={rank_id:r.rank_id,cycle_id:r.cycle_id,value:duration};buckets.set(key,b);
 }
 const ordered=[...buckets.values()].sort((a,b)=>a.region-b.region||a.position_mass/a.sum_ns-b.position_mass/b.sum_ns||a.mask-b.mask||a.gap-b.gap);
 const totals=Object.fromEntries(definitions.rows.map(r=>[r.key,0])),envelopes={},segments=[];let cursor=0,overlap=0;
 for(const b of ordered){const duration=b.sum_ns/n,parents=[...new Set(definitions.children.filter(d=>b.mask&d.bit).map(d=>d.parent))].sort();if(!parents.length)parents.push('free');
  segments.push({region:b.region,mask:b.mask,gap:b.gap,start_ns:cursor,end_ns:cursor+duration,duration_ns:duration,count:b.count,max_sample:b.max_sample,parents});
  for(const parent of parents){totals[parent]+=duration;if(!envelopes[parent])envelopes[parent]=[cursor,cursor+duration];else envelopes[parent][1]=cursor+duration;}
  if(parents.length>1)overlap+=duration;cursor+=duration;
 }
 return {available:true,sample_count:n,eligible_count:n,duration_ns:cursor,segments,totals,envelopes,overlap_ns:overlap};
}
function meanTraceSelected(){const s=overviewCurrent,ids=new Set(s.scope.rank_ids);return D.overview.records.filter(r=>ids.has(r.rank_id)&&r.ordinal>=s.scope.start&&(s.scope.end==null||r.ordinal<=s.scope.end)&&!(s.scope.exclude_first&&r.first));}
function showMeanTraceDetail(index,key){
 const trace=overviewMeanTrace,defs=D.overview.trace_definitions,cell=trace?.segments[index];if(!cell)return;
 const row=defs.rows.find(r=>r.key===key)||defs.children.find(r=>r.key===key),label=cell.mask?defs.regions[cell.region]:defs.gap_positions[cell.gap];
 const sample=cell.max_sample;
 $('overview-trace-detail').innerHTML='<strong>'+esc(row?.name||key)+'</strong> · '+esc(label)+' · 平均 '+meanTraceDuration(cell.duration_ns)+' · '+cell.count+' / '+trace.sample_count+' 个周期出现该活动组合。该色块合并了同类零散片段。'+
  (sample?' <button class="mean-trace-evidence" id="overview-trace-example">查看最大贡献样本：Rank '+esc(sample.rank_id)+'，'+esc(sample.cycle_id)+'</button>':'');
 if(sample)$('overview-trace-example').onclick=()=>overviewLocate({...sample,metric:row?.parent||key});
}
function renderMeanTrace(){
 const defs=D.overview.trace_definitions,trace=meanTraceSummary(meanTraceSelected(),defs);overviewMeanTrace=trace;
 if(!trace.available){$('overviewStageChart').innerHTML='<p class="muted">平均周期 Tracing 暂不可用：'+esc(trace.reason)+'。可定位样本 '+trace.eligible_count+' / '+trace.sample_count+'；阶段统计继续显示在下表。</p>';$('overview-trace-detail').textContent='';$('overview-trace-free').textContent='';return;}
 const expanded=$('overview-trace-expand').checked,rows=[];
 for(const parent of defs.rows){if(parent.key==='other'&&!trace.totals.other)continue;rows.push(parent);
  if(expanded&&parent.key!=='free')for(const child of defs.children.filter(c=>c.parent===parent.key&&trace.segments.some(s=>s.mask&c.bit)))rows.push({...child,color:parent.color,child:true});}
 const canvas=Math.max(700,$('overviewStageChart').clientWidth-24),left=canvas<1000?220:265,right=canvas-132,width=right-left-25,rowHeight=43,top=64,axisEnd=Math.max(1,trace.duration_ns),height=top+rows.length*rowHeight+54;
 let svg=svgOpen(canvas,height,'NPU 平均周期 Tracing');
 svg+=svgText(left,15,'统计示意 · '+overviewCurrent.rank_count+' Rank · '+trace.sample_count+' 个周期 · 平均观察区间 '+ms(trace.duration_ns)+' ms',12);
 const divisions=canvas<1000?2:4;
 for(let i=0;i<=divisions;i++)svg+=svgText(left+width*i/divisions,38,ms(axisEnd*i/divisions)+' ms',11,i===0?'start':i===divisions?'end':'middle').replace('<text ','<text data-mean-axis="'+i+'" ');
 svg+=svgText(right,38,'平均活动时间',11);
 const x=t=>left+width*t/axisEnd;
 rows.forEach((row,i)=>{
  const y=top+i*rowHeight,isChild=!!row.child;
  svg+='<g data-mean-lane="'+esc(row.key)+'" data-child="'+isChild+'">';
  svg+=svgText(isChild?22:5,y+17,(isChild?'↳ ':'')+row.name,isChild?11:12);
  svg+='<line x1="'+left+'" x2="'+(left+width)+'" y1="'+(y+12)+'" y2="'+(y+12)+'" stroke="#e8eef5"/>';
  if(!isChild&&['target','draft'].includes(row.key)&&trace.envelopes[row.key]){const [a,b]=trace.envelopes[row.key];svg+='<rect class="mean-envelope" data-envelope="'+row.key+'" x="'+x(a)+'" y="'+(y-5)+'" width="'+width*(b-a)/axisEnd+'" height="34" rx="3" fill="none" stroke="'+row.color+'" stroke-dasharray="5 4" stroke-opacity=".65"/>';}
  let total=0;
  trace.segments.forEach((cell,index)=>{
   const hit=isChild?!!(cell.mask&row.bit):cell.parents.includes(row.key);if(!hit)return;total+=cell.duration_ns;
   const a=x(cell.start_ns),w=width*cell.duration_ns/axisEnd;
   const pos=cell.mask?defs.regions[cell.region]:defs.gap_positions[cell.gap];
   const title=row.name+' · '+pos+' · 平均 '+meanTraceDuration(cell.duration_ns)+'；'+cell.count+'/'+trace.sample_count+' 周期出现。统计示意：同类零散片段合并展示。';
   svg+='<rect data-mean-cell="'+index+'" data-mean-row="'+esc(row.key)+'" data-duration-ns="'+cell.duration_ns+'" data-start-ns="'+cell.start_ns+'" '+(row.key==='free'?'data-free-position="'+esc(pos)+'" ':'')+'tabindex="0" role="button" aria-label="'+esc(title)+'" x="'+a+'" y="'+y+'" width="'+w+'" height="24" fill="'+row.color+'" fill-opacity="'+(isChild?'.82':'1')+'"><title>'+esc(title)+'</title></rect>';
   if(row.key==='free'&&w>=100)svg+=svgText(a+w/2,y+16,pos+' '+ms(cell.duration_ns)+' ms',10,'middle').replace('<text ','<text pointer-events="none" ');
  });
  const matching=trace.segments.filter(s=>isChild?!!(s.mask&row.bit):s.parents.includes(row.key));
  const largest=matching.length?matching.reduce((a,b)=>a.duration_ns>=b.duration_ns?a:b):null;
  svg+=(largest?'<g tabindex="0" role="button" data-mean-cell="'+trace.segments.indexOf(largest)+'" data-mean-row="'+esc(row.key)+'">':'')+svgText(right,y+17,meanTraceDuration(total),12)+(largest?'</g>':'');
  // Give a short phase an external label while retaining its true bar width.
  if(!isChild&&row.key!=='free'&&matching.length&&width*total/axisEnd<48){
   const cell=matching.reduce((a,b)=>a.duration_ns>=b.duration_ns?a:b),anchor=x((cell.start_ns+cell.end_ns)/2),labelX=Math.min(left+width-110,anchor+18);
   svg+='<path d="M '+anchor+' '+(y+4)+' L '+labelX+' '+(y-7)+'" fill="none" stroke="'+row.color+'" pointer-events="none"/>'+svgText(labelX+3,y-8,'合计 '+ms(total)+' ms',10);
  }
  svg+='</g>';
 });
 svg+=svgText(left,top+rows.length*rowHeight+20,'实色：活动 / Free；虚线框：模型阶段首尾范围',11);
 $('overviewStageChart').innerHTML=svg+'</svg>';
 $('overview-trace-free').textContent='Free 分段均值：'+defs.gap_positions.map((name,i)=>({name,total:trace.segments.filter(s=>!s.mask&&s.gap===i).reduce((n,s)=>n+s.duration_ns,0)})).filter(p=>p.total>0).map(p=>p.name+' '+meanTraceDuration(p.total)).join('；')+'。';
 $('overviewStageChart').querySelectorAll('[data-mean-cell]').forEach(el=>{el.onclick=()=>showMeanTraceDetail(Number(el.dataset.meanCell),el.dataset.meanRow);el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();el.click();}}});
 $('overview-trace-detail').textContent='悬停查看片段统计；点击色块查看来源样本。图中位置按分区内平均相对位置排列，不表示某次连续执行。';
}
'''
