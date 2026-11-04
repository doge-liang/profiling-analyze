function summarizeRankResources(records,rankOrder,range){
 return rankOrder.map(rank=>{
  const selected=records.filter(r=>r.rank_id===rank&&r.ordinal>=range[0]&&r.ordinal<=range[1]);
  const totals={compute:0,comm:0,overlap:0,free:0,duration:0,compute_only:0,comm_only:0,other:0};
  let valid=0;
  for(const r of selected){
   const t=r.resource_times,duration=r.metrics.duration;
   if(!t||!['compute','comm','overlap','free'].every(k=>Number.isFinite(t[k])&&t[k]>=0)||!Number.isFinite(duration)||duration<=0)continue;
   if(t.overlap>Math.min(t.compute,t.comm)+1||t.free>duration+1)continue;
   const other=duration-(t.compute+t.comm-t.overlap+t.free);
   if(other < -1)continue;
   for(const k of ['compute','comm','overlap','free'])totals[k]+=t[k];
   totals.duration+=duration;
   totals.compute_only+=Math.max(0,t.compute-t.overlap);
   totals.comm_only+=Math.max(0,t.comm-t.overlap);
   totals.other+=Math.max(0,other);
   valid++;
  }
  const available=valid===selected.length&&valid>0;
  return {rank_id:rank,sample_count:selected.length,valid_count:valid,available,totals:available?totals:null,
   compute_ratio:available?totals.compute/totals.duration:null,comm_ratio:available?totals.comm/totals.duration:null};
 });
}
function orderRankResources(rows,key,limit,mode='sum'){
 const sorted=[...rows].sort((a,b)=>{
  if(key==='rank')return Number(a.rank_id)-Number(b.rank_id);
  if(a.available!==b.available)return a.available?-1:1;
  const value=r=>(r.totals?.[key]??0)/(mode==='mean'?Math.max(1,r.sample_count):1);
  return value(b)-value(a)||Number(a.rank_id)-Number(b.rank_id);
 });
 return limit==='all'?sorted:sorted.slice(0,Number(limit));
}
