__MULTI_RANK_HELPERS__

const MULTI_RANK_SERIES=[
 {key:'compute_only',label:'计算任务（未重叠）',color:'#2366c8'},
 {key:'overlap',label:'计算与通信重叠',color:'#009d84'},
 {key:'comm_only',label:'通信任务（未重叠）',color:'#2faab4'},
 {key:'free',label:'Free',color:'#cbd5e2'},
 {key:'other',label:'其他设备活动',color:'#8b65d9'}
];
let currentRankOverview=[];
function multiRankRows(){
 return orderRankResources(summarizeRankResources(D.records,rankIds,state.rankRange),state.rankOverviewSort,state.rankOverviewTop,state.rankOverviewMode);
}
function multiRankValue(row,key){return row.available?row.totals[key]/(state.rankOverviewMode==='mean'?row.sample_count:1):null}
function rankOverviewExport(){return {step_range:[...state.rankRange],layout:state.rankOverviewLayout,mode:state.rankOverviewMode,sort:state.rankOverviewSort,top:state.rankOverviewTop,rows:multiRankRows()}}
function niceRankAxis(value){const raw=Math.max(1e-6,value)/5,p=Math.pow(10,Math.floor(Math.log10(raw))),q=raw/p,step=(q<=1?1:q<=2?2:q<=2.5?2.5:q<=5?5:10)*p;return step*5}
function multiRankOverview(){
 const host=$('multi-rank-chart');if(!host)return;
 currentRankOverview=multiRankRows();
 for(const [id,key]of [['multi-rank-layout','rankOverviewLayout'],['multi-rank-mode','rankOverviewMode'],['multi-rank-sort','rankOverviewSort'],['multi-rank-top','rankOverviewTop']])$(id).value=state[key];
 const rows=currentRankOverview,available=rows.filter(r=>r.available),mode=state.rankOverviewMode==='mean'?'平均每 Step':'累计耗时';
 $('multi-rank-scope').textContent=`${rows.length} / ${rankIds.length} Rank · Step ${state.rankRange[0]}–${state.rankRange[1]} · ${mode}`;
 $('multi-rank-legend').innerHTML=MULTI_RANK_SERIES.map(s=>`<span><i style="background:${s.color}"></i>${s.label}</span>`).join('')+'<span><i class="rank-ratio-line" style="--ratio-color:#1677ff"></i>计算占比</span><span><i class="rank-ratio-line" style="--ratio-color:#e3528a"></i>通信占比</span>';
 if(!available.length){host.innerHTML='<div class="empty">当前范围没有完整的逐周期资源摘要，请使用新版设备报告模板重新生成。</div>';$('multi-rank-note').textContent='已有单 Rank 明细仍可查看。';return;}
 const W=Math.max(560,Math.min(1320,host.clientWidth)),L=W<850?57:75,R=57,P=W-L-R,T=39,H=290,B=T+H,clustered=state.rankOverviewLayout==='clustered',gw=P/Math.max(1,rows.length);
 const maximum=Math.max(...available.map(r=>clustered?Math.max(...MULTI_RANK_SERIES.map(s=>multiRankValue(r,s.key))):multiRankValue(r,'duration')))/NS,axis=niceRankAxis(maximum);
 const y=n=>B-n/NS/axis*H,yr=ratio=>B-ratio*H;let body='';
 body+=`<text x="3" y="14">耗时（ms）</text><text x="${W-4}" y="14" text-anchor="end">占比</text>`;
 for(let i=0;i<=5;i++){const line=B-H*i/5;body+=`<line x1="${L}" x2="${W-R}" y1="${line}" y2="${line}" stroke="#e1e9f3" stroke-dasharray="4 4"/><text x="${L-9}" y="${line+4}" text-anchor="end">${fmt(axis*i/5,axis<10?1:0)}</text><text x="${W-R+10}" y="${line+4}">${i*20}%</text>`;}
 const ratios={compute:[],comm:[]};
 rows.forEach((r,i)=>{
  const center=L+(i+.5)*gw,bw=Math.max(3,Math.min(58,gw*.66)),chosen=r.rank_id===state.rank;
  body+=`<g data-rank-resource="${esc(r.rank_id)}" tabindex="0" role="button" aria-label="Rank ${esc(r.rank_id)}，${r.available?mode+' '+ms(multiRankValue(r,'duration'))+' ms':'数据不完整'}" aria-pressed="${chosen}">`;
  body+=`<rect x="${L+i*gw+1}" y="${T-5}" width="${Math.max(1,gw-2)}" height="${H+10}" rx="3" fill="${chosen?'#edf5ff':'transparent'}" stroke="${chosen?'#adc8e9':'none'}"/>`;
  if(r.available){
   let cursor=0;
   MULTI_RANK_SERIES.forEach((s,j)=>{
    const n=multiRankValue(r,s.key),height=n/NS/axis*H,w=clustered?bw/5-1:bw,x=clustered?center-bw/2+j*bw/5:center-bw/2,top=clustered?y(n):y(cursor+n);
    body+=`<rect data-rank-part="${s.key}" x="${x}" y="${top}" width="${Math.max(.5,w)}" height="${Math.max(0,height)}" fill="${s.color}"/>`;cursor+=n;
   });
   if(!clustered&&gw>48)body+=`<text x="${center}" y="${Math.max(T+10,y(multiRankValue(r,'duration'))-7)}" text-anchor="middle">${fmt(multiRankValue(r,'duration')/NS,1)}</text>`;
   for(const [key,ratio,color]of [['compute',r.compute_ratio,'#1677ff'],['comm',r.comm_ratio,'#e3528a']]){
    ratios[key].push([center,yr(ratio)]);body+=`<circle cx="${center}" cy="${yr(ratio)}" r="3.5" fill="${color}" stroke="white" stroke-width="1.2"/>`;
   }
  }else{body+=`<text x="${center}" y="${B-15}" text-anchor="middle">—</text>`;ratios.compute.push(null);ratios.comm.push(null);}
  body+=`<text class="lane-label" x="${center}" y="${B+23}" text-anchor="middle">${esc(r.rank_id)}</text></g>`;
 });
 for(const [key,color]of [['compute','#1677ff'],['comm','#e3528a']]){
  let run=[];const finish=()=>{if(run.length>1)body+=`<polyline points="${run.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="1.7" pointer-events="none"/>`;run=[]};
  for(const point of ratios[key]){if(point)run.push(point);else finish()}finish();
 }
 body+=`<text x="${W-R}" y="${B+43}" text-anchor="end">Rank</text>`;
 host.innerHTML=svg(W,B+51,body,'多 Rank 计算与通信总览')+'<div class="rank-comparison-tooltip" id="multi-rank-tooltip" role="tooltip" hidden></div>';
 $('multi-rank-note').textContent='各 Rank 分别统计所选 Step，尚未确认跨 Rank 的同轮对应关系。柱形图单列计算与通信的重叠时间，只计一次；其他活动包括独立数据搬运及尚未细分的设备活动。计算、通信占比均包含重叠部分，以该 Rank 所选周期的累计时长为分母。通信任务包含融合算子。'+(state.rankOverviewMode==='sum'?'累计为周期窗口耗时之和，窗口间可能重叠。':'');
}
function rankOverviewTooltip(rank,event){
 const row=currentRankOverview.find(r=>r.rank_id===rank),tip=$('multi-rank-tooltip'),host=$('multi-rank-chart');if(!row||!tip)return;
 tip.innerHTML=`<strong>Rank ${esc(rank)}</strong><span class="rank-tooltip-scope">${row.valid_count} / ${row.sample_count} Step · ${state.rankOverviewMode==='mean'?'平均每 Step':'累计耗时'}</span>`;
 if(row.available){
  tip.innerHTML+=MULTI_RANK_SERIES.map(s=>`<div><span><i style="background:${s.color}"></i>${s.label}</span><b>${ms(multiRankValue(row,s.key))} ms</b></div>`).join('');
  tip.innerHTML+=`<div class="rank-tooltip-total"><span>周期总耗时</span><b>${ms(multiRankValue(row,'duration'))} ms</b></div><div><span>计算占比</span><b>${pct(row.totals.compute,row.totals.duration)}</b></div><div><span>通信占比</span><b>${pct(row.totals.comm,row.totals.duration)}</b></div><small>点击查看该 Rank 的 Step 明细</small>`;
 }else tip.innerHTML+='<p>当前范围的资源统计不完整，缺失项保留为空。</p>';
 tip.hidden=false;const b=host.getBoundingClientRect(),x=event?.clientX!=null?event.clientX-b.left:host.clientWidth/2,y=event?.clientY!=null?event.clientY-b.top:30;
 tip.style.left=Math.max(6,Math.min(x+15,host.clientWidth-tip.offsetWidth-6))+'px';tip.style.top=Math.max(6,Math.min(y+12,host.clientHeight-tip.offsetHeight-6))+'px';
}
function initMultiRankOverview(){
 for(const [id,key]of [['multi-rank-layout','rankOverviewLayout'],['multi-rank-mode','rankOverviewMode'],['multi-rank-sort','rankOverviewSort'],['multi-rank-top','rankOverviewTop']])$(id).onchange=()=>{state[key]=$(id).value;multiRankOverview()};
 const host=$('multi-rank-chart');
 host.onpointermove=e=>{const row=e.target.closest('[data-rank-resource]');if(row)rankOverviewTooltip(row.dataset.rankResource,e)};
 host.onpointerleave=()=>{const t=$('multi-rank-tooltip');if(t)t.hidden=true};
 host.onfocusin=e=>{const row=e.target.closest('[data-rank-resource]');if(row)rankOverviewTooltip(row.dataset.rankResource)};
 host.onfocusout=()=>{const t=$('multi-rank-tooltip');if(t)t.hidden=true};
 const choose=row=>{state.rank=row.dataset.rankResource;$('rank-id').value=state.rank;safe(rankView)};
 host.onclick=e=>{const row=e.target.closest('[data-rank-resource]');if(row)choose(row)};
 host.onkeydown=e=>{const row=e.target.closest('[data-rank-resource]');if(row&&(e.key==='Enter'||e.key===' ')){e.preventDefault();choose(row)}if(e.key==='Escape'){const t=$('multi-rank-tooltip');if(t)t.hidden=true}};
}
