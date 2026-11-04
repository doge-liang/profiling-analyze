"""DP synchronization anchors shown on their own Host clock."""

SYNC_JS = r'''
function syncData(report){return obj(structureDetail(report).dp_sync);}
function syncRoleBindings(report,ids){
 const data=syncData(report),anchors=array(data.anchors),steps=array(structureDetail(report).steps),bindings=[];
 // Match the saved identity link, never Host/NPU time proximity or call order.
 for(const sid of ids){
  const pairs=array(data.step_pairs).filter(p=>p.step_id===sid);if(pairs.length!==1||pairs[0].status!=='available')continue;
  const members=['main','draft'].map(role=>anchors.filter(a=>a.step_id===sid&&a.role===role));
  if(members.some(rows=>rows.length!==1||rows[0].status!=='available'))continue;
  for(const rows of members){const anchor=rows[0],matches=steps.filter(s=>s.step_id===sid&&s.scope===anchor.role);
   if(matches.length!==1)continue;const device=matches[0];
   if(!anchor.source_event_id||device.host_sync_event_id!==anchor.source_event_id||!device.clock_id||device.start_ns==null||device.end_ns==null||anchor.start_ns==null||anchor.end_ns==null)continue;
   try{if(BigInt(device.end_ns)<=BigInt(device.start_ns)||BigInt(anchor.end_ns)<=BigInt(anchor.start_ns))continue;}catch(_){continue;}
   bindings.push({step_id:sid,role:anchor.role,anchor,device});
  }
 }
 return bindings;
}
function chooseSyncRole(rank,sid,role){
 const selector=$('detail-rank');if(![...selector.options].some(o=>o.value===String(rank)))return;
 selector.value=String(rank);structureStepOptions('detail');
 if(![...$('detail-step').options].some(o=>o.value===sid))return;
 $('detail-step').value=sid;$('detail-scope').value=role;structureState.step=sid;structureRank();
 $('rank-analysis').scrollIntoView({block:'start'});
}
function syncStepLabel(sid){const number=String(sid).match(/:execute:(\d+)$/);return number?'Step '+number[1]:String(sid);}
function syncTimeline(id,anchors,stepId){
 const parent=reset(id),rows=anchors.filter(a=>a.step_id===stepId&&a.status==='available');
 if(rows.length!==2||!rows.some(a=>a.role==='main')||!rows.some(a=>a.role==='draft')){empty(parent,'此 Step 缺少可用的 Target / Draft 同步对。');return;}
 const origin=rows.map(a=>BigInt(a.start_ns)).reduce((a,b)=>a<b?a:b),end=rows.map(a=>BigInt(a.end_ns)).reduce((a,b)=>a>b?a:b),span=Number(end-origin),left=200,width=650;
 const chart=svg(parent,1060,155,'Target / Draft DP 同步的 Host 时间线');shape(chart,'text',{x:left,y:17},'Host 相对时间 · '+stepId);shape(chart,'text',{x:left+width,y:17,'text-anchor':'end'},ms(span));
 for(const [i,role]of ['main','draft'].entries()){const row=rows.find(a=>a.role===role),y=36+i*45,x=left+Number(BigInt(row.start_ns)-origin)/Math.max(1,span)*width,w=Number(BigInt(row.end_ns)-BigInt(row.start_ns))/Math.max(1,span)*width,label=role==='main'?'Target DP 同步':'Draft DP 同步';shape(chart,'text',{x:8,y:y+16},label);shape(chart,'line',{x1:left,x2:left+width,y1:y+10,y2:y+10,stroke:'#dbe4ef'});const bar=shape(chart,'rect',{x,y,width:w,height:20,fill:role==='main'?'#2366c8':'#008978'});shape(bar,'title',{},label+' · '+ms(row.duration_ns)+' · '+row.source_event_id);shape(chart,'line',{x1:x+w,x2:x+w,y1:y-5,y2:y+28,stroke:'#516581','stroke-dasharray':'3 2'});shape(chart,'text',{x:880,y:y+16},ms(row.duration_ns));}
 note(parent,'Host 原点 '+origin.toString()+' ns。虚线标记同步结束；NPU 执行边界见设备时间线，两侧时钟尚未校准。');
}
function structureSyncSummary(report,ids){
 const data=syncData(report),parent=reset('dp-sync-statistics'),anchors=array(data.anchors),usable=anchors.filter(a=>a.status==='available'&&ids.has(a.step_id)),observed=obj(data.observed_counts);
 $('dp-sync-counts').textContent=Object.keys(observed).length?'本 Rank 全部采集记录：Target '+observed.main+' 次，Draft '+observed.draft+' 次。当前阶段范围选择 '+ids.size+' 个 Step。':'未提供 DP 同步锚点记录。';
 table(parent,['角色','当前范围可用调用','同步函数平均耗时','累计同步耗时','内部 all_reduce 平均耗时','内部 wait 平均耗时'],['main','draft'].map(role=>{const rows=usable.filter(a=>a.role===role),stats=structureStats(rows.map(a=>a.duration_ns));return [role==='main'?'Target':'Draft',rows.length+' / '+ids.size,structureTime(stats.mean),structureTime(stats.total),structureTime(structureStats(rows.map(a=>a.all_reduce_ns)).mean),structureTime(structureStats(rows.map(a=>a.wait_ns)).mean)];}));
 const pairs=array(data.step_pairs).filter(p=>ids.has(p.step_id)&&p.status==='available');structureSelect('dp-sync-step',pairs.map(p=>[p.step_id,p.step_id]));syncTimeline('dp-sync-timeline',anchors,$('dp-sync-step').value);
 const evidence=reset('dp-sync-evidence');details(evidence,'同步调用链与来源',{anchors:anchors.filter(a=>ids.has(a.step_id)),step_pairs:array(data.step_pairs).filter(p=>ids.has(p.step_id)),sources:data.sources,unowned_calls:data.unowned_calls});
}
'''
