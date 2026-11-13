const resourceLabels=['Cube','Vector','AIC MTE2','AIV MTE2'];
const resourceColors=['#2366c8','#009d84','#8b5be2','#d5779f'];
function diagnosticSvg(width,height,body,label,axes){return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${safe(label)}" data-x-title="${safe(axes.x)}" data-y-title="${safe(axes.y)}">${body}</svg>`;}
function horizontalAxes({left,plot,top,bottom,maximum,xTitle,yTitle,percentage=false}){
 let body=`<g class="chart-axes" data-axis-maximum="${maximum}" fill="#52637a"><text x="2" y="${top-12}">纵轴 · ${safe(yTitle)}</text>`;
 for(let index=0;index<=4;index++){
  const x=left+plot*index/4,value=maximum*index/4;
  body+=`<line x1="${x}" x2="${x}" y1="${top}" y2="${bottom}" stroke="#e4eaf2"/><line x1="${x}" x2="${x}" y1="${bottom}" y2="${bottom+4}" stroke="#94a3b8"/><text class="axis-tick" x="${x}" y="${bottom+19}" text-anchor="middle">${axisNumber(value)}${percentage?'%':''}</text>`;
 }
 body+=`<path d="M${left},${top}V${bottom}H${left+plot}" fill="none" stroke="#94a3b8"/><text x="${left+plot/2}" y="${bottom+39}" text-anchor="middle">${safe(xTitle)}</text></g>`;
 return body;
}
function operatorRowsFor(group,c,r,view){
 const target=r.types[group.kind];
 return group.operators.map(op=>{
  let duration=op.source_ms;
  if(view==='target'){
   if(op.modeled){const baseline=target.source[op.modeled],projected=target.target[op.modeled];duration=projected===null?null:baseline>0?duration*projected/baseline:duration;}
   duration=duration===null?null:duration*target.count;
   if(Object.values(target.target).every(value=>value===null))duration=null;
  }
  return {...op,duration};
 });
}
function renderOperatorRanking(host,rows,{xTitle='算子耗时（ms）',timeUnit='ms'}={}){
 const valid=rows.filter(row=>row.duration!==null&&Number.isFinite(row.duration));
 const total=valid.reduce((sum,row)=>sum+row.duration,0);
 const top=[...valid].sort((a,b)=>b.duration-a.duration||a.key.localeCompare(b.key)).slice(0,20);
 if(!top.length){host.innerHTML='<p class="sub">当前范围没有可展示的算子耗时。</p>';return;}
 const width=Math.max(560,host.clientWidth),left=Math.min(245,width*.39),right=105,plot=width-left-right,step=16,topY=58;
 const maximum=Math.max(...top.map(row=>row.duration),.001)*1.06;
 const bottom=topY+top.length*step+2;
 let body=horizontalAxes({left,plot,top:topY,bottom,maximum,xTitle,yTitle:'算子（Top 20）'});
 body+=`<g class="share-axis" fill="#15803d"><line x1="${left}" x2="${left+plot}" y1="40" y2="40" stroke="#15803d"/>`;
 for(let index=0;index<=4;index++){const x=left+plot*index/4;body+=`<line x1="${x}" x2="${x}" y1="35" y2="40" stroke="#15803d"/><text x="${x}" y="29" text-anchor="middle">${index*25}%</text>`;}
 body+='</g>';
 const points=[];
 top.forEach((row,index)=>{
  const y=topY+index*step,share=total>0?row.duration/total:0,x=left+share*plot;
  body+=`<g><title>${safe(row.name)}\n${safe(JSON.stringify(row.signature))}\n耗时 ${n(row.duration)} ${timeUnit} · 占比 ${(share*100).toFixed(2)}%</title><text x="2" y="${y+10}">${safe(row.name.length>32?row.name.slice(0,30)+'…':row.name)}</text><rect x="${left}" y="${y}" width="${row.duration/maximum*plot}" height="12" fill="#245bce" rx="2"/><text x="${width-3}" y="${y+10}" text-anchor="end">${n(row.duration)} · ${(share*100).toFixed(1)}%</text></g>`;
  points.push([x,y+6]);
 });
 body+=`<polyline data-series="operator-share" points="${points.map(point=>point.join(',')).join(' ')}" fill="none" stroke="#15803d" stroke-width="2"/>`;
 points.forEach(([x,y])=>{body+=`<circle cx="${x}" cy="${y}" r="2.4" fill="#15803d"/>`;});
 body+=`<text x="${left}" y="${bottom+60}" fill="#617188">占比分母 · 已知算子 ${n(total)} ${timeUnit}</text>`;
 host.innerHTML=diagnosticSvg(width,bottom+72,body,'Top 20 算子耗时与绿色占比线',{x:xTitle,y:'算子（Top 20）'});
}
function renderStageBreakdown(group,c,r){
 const target=r.types[group.kind];
 const parameters=inputs();
 const invalidTarget=Object.values(target.target).every(value=>value===null);
 const topk=group.kind==='SWA'?parameters.dk:parameters.k;
 const computeChange=target.source.gmm===null?
  (parameters.gmmMethod==='measured'||topk===c.params.source_k?0:NaN):target.target.gmm-target.source.gmm;
 const stages=group.stages.map(stage=>({label:stage.label,source:stage.source_ms,
  target:invalidTarget?NaN:stage.source_ms+(['dispatch','combine'].includes(stage.key)?(target.target[stage.key]===null?NaN:target.target[stage.key]-target.source[stage.key]):stage.key==='experts'?computeChange:0)}));
 const host=$('stageBreakdown'),width=Math.max(560,host.clientWidth),left=Math.min(230,width*.39),right=100,plot=width-left-right,step=29,top=36;
 const maximum=Math.max(.001,...stages.flatMap(row=>[row.source,row.target]).filter(Number.isFinite))*1.05;
 const bottom=top+stages.length*step;
 let body=horizontalAxes({left,plot,top,bottom,maximum,xTitle:'平均每层阶段耗时（ms/层）',yTitle:'阶段'});
 body+=`<text x="${left}" y="12" fill="#617188">源实测参考（蓝） / 目标估计（橙）</text>`;
 stages.forEach((row,index)=>{const y=top+index*step;body+=`<text x="2" y="${y+15}">${safe(row.label)}</text>`;
  [row.source,row.target].forEach((value,series)=>{if(Number.isFinite(value))body+=`<rect x="${left}" y="${y+series*10}" width="${value/maximum*plot}" height="8" fill="${series?'#ce9145':'#245bce'}"><title>${safe(row.label)} · ${series?'目标估计':'源实测参考'} ${n(value)} ms/层</title></rect>`;});
  body+=`<text x="${width-3}" y="${y+15}" text-anchor="end">${n(row.source)} / ${n(row.target)}</text>`;
 });
 host.innerHTML=diagnosticSvg(width,bottom+53,body,'实测与外推的拆阶段耗时柱形图',{x:'平均每层阶段耗时（ms/层）',y:'阶段'});
 $('stageScopeNote').textContent=`${group.kind} 单层平均区间分解。源阶段合计 ${n(stages.reduce((sum,row)=>sum+row.source,0))} ms/层，目标 ${n(target.wall)} ms/层。阶段已计入层区间。`;
}
function renderResourceViews(group){
 const source=[...group.operators].sort((a,b)=>b.source_ms-a.source_ms);
 const heat=source.slice(0,12);
 $('operatorHeatmap').innerHTML='<table class="heatmap"><caption>资源流水线（列）　纵轴 · 算子（实测耗时 Top 12）</caption><thead><tr><th>算子 / 资源流水线</th>'+resourceLabels.map(label=>`<th>${label}</th>`).join('')+'</tr></thead><tbody>'+heat.map(row=>'<tr><td title="'+safe(row.name)+'">'+safe(row.name.slice(0,40))+'</td>'+resourceLabels.map((_,index)=>{const value=row.ratios?.[index];return value===null||value===undefined?'<td>—</td>':`<td data-measured-ratio="${value}" style="background:rgba(35,102,200,${.04+Math.min(1,value)*.34})" title="实测周期加权活动占比">${(value*100).toFixed(2)}%</td>`;}).join('')+'</tr>').join('')+'</tbody></table><div class="heatmap-scale"><span>实测活动占比</span><span>0%</span><i></i><span>100%</span></div>';
 const dimension=Number($('resourceDimension').value);
 const totals=resourceLabels.map((_,index)=>source.reduce((sum,row)=>sum+(row.times_us?.[index]??0),0));
 const selected=source.filter(row=>row.times_us?.[dimension]!==null&&row.times_us?.[dimension]!==undefined).sort((a,b)=>b.times_us[dimension]-a.times_us[dimension]).slice(0,12);
 const host=$('operatorContribution'),width=Math.max(560,host.clientWidth),left=Math.min(245,width*.39),right=65,plot=width-left-right,step=25;
 if(!selected.length||!totals[dimension]){host.innerHTML='<p class="sub">当前流水线缺少有效资源时间分母。</p>';return;}
 const top=36,bottom=top+selected.length*step;
 const maxPercent=Math.max(...selected.flatMap(row=>resourceLabels.map((_,field)=>totals[field]>0?(row.times_us?.[field]??0)/totals[field]*100:0)));
 const axisStep=10**Math.floor(Math.log10(maxPercent))/4;
 const axisMaximum=Math.min(100,Math.ceil(maxPercent*1.08/axisStep)*axisStep);
 let body=horizontalAxes({left,plot,top,bottom,maximum:axisMaximum,xTitle:'资源时间贡献（%）',yTitle:'算子（实测 Top 12）',percentage:true});
 body+=`<text x="${left}" y="13" fill="#617188">按实测 ${resourceLabels[dimension]} 贡献排序</text>`;
 selected.forEach((row,index)=>{const y=top+index*step;body+=`<text x="2" y="${y+11}">${safe(row.name.slice(0,32))}</text>`;
  resourceLabels.forEach((label,field)=>{const value=row.times_us?.[field];if(value!==null&&value!==undefined&&totals[field]>0){const share=value/totals[field];body+=`<rect x="${left}" y="${y+field*4}" width="${share*100/axisMaximum*plot}" height="3" fill="${resourceColors[field]}" opacity="${field===dimension?1:.6}"><title>实测 ${label} ${n(value)} μs · ${ (share*100).toFixed(2)}%</title></rect>`;}});
  body+=`<text x="${width-3}" y="${y+11}" text-anchor="end">${(row.times_us[dimension]/totals[dimension]*100).toFixed(1)}%</text>`;
 });
 host.innerHTML=diagnosticSvg(width,bottom+53,body,'实测算子资源贡献图',{x:'资源时间贡献（%）',y:'算子（实测 Top 12）'});
}
function renderOperatorDiagnostics(){
 const c=currentCase();if(!c)return;
 const evidence=DATA.operators?.[c.id],kind=$('operatorKind').value;
 const group=evidence?.groups.find(item=>item.kind===kind);
 if(!group){for(const id of ['operatorTop20','stageBreakdown','operatorHeatmap','operatorContribution'])$(id).innerHTML='<p class="sub">当前参考层缺少算子阶段证据。</p>';return;}
 const r=estimate(c,inputs()),view=$('operatorView').value;
 const rows=operatorRowsFor(group,c,r,view);
 const layerCount=r.types[kind].count;
 $('operatorViewNote').textContent=(view==='target'?
  `Top 20 及明细展示${group.role==='draft'?'草稿':'主模型'} ${kind} 的 ${layerCount} 个目标层累计估计，计算为估计平均每层算子耗时 × ${layerCount}。`:
  `Top 20 及明细展示源参考层 ${group.reference_layers.join(', ')} 的平均每层算子累计耗时。同一层内该算子的多次调用先累计，再对参考层和保留周期求平均。`)+
  ' 阶段图展示源/目标平均每层对照，资源热力图和贡献图使用实测 PMU。';
 $('operatorScopeNote').textContent=`${c.id} · ${c.rank} · ${kind}`+(r.available?'':' · 部分估算不可用');
 $('operatorResourceNote').textContent=`实测参考层 ${group.reference_layers.join(', ')}。资源热力图与贡献图固定使用这些参考层的实测 PMU。${group.resource_reason||''} 未能分摊至完整签名的建模项 ${Object.keys(group.matched).filter(key=>!group.matched[key]).join(', ')||'无'}。`;
 renderOperatorRanking($('operatorTop20'),rows,{xTitle:view==='source'?'实测平均耗时（ms/参考层）':'目标同类层累计耗时（ms）',timeUnit:view==='source'?'ms/参考层':'ms'});renderStageBreakdown(group,c,r);renderResourceViews(group);
 $('operatorDetails').innerHTML='<table><thead><tr><th>算子 / 归档签名</th><th>源参考 ms/层</th><th>当前视图 ms</th>'+resourceLabels.map(label=>`<th>实测 ${label}</th>`).join('')+'</tr></thead><tbody>'+rows.map(row=>`<tr><td>${safe(row.name)}<details><summary>签名</summary>${safe(JSON.stringify(row.signature))}</details></td><td>${n(row.source_ms)}</td><td>${n(row.duration)}</td>`+resourceLabels.map((_,index)=>`<td>${row.ratios?.[index]==null?'—':(row.ratios[index]*100).toFixed(2)+'%'}${row.coverage?.[index]?'<small> · '+row.coverage[index].ratio_calls+'/'+row.coverage[index].total_calls+' 次</small>':''}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
 $('exportOperators').onclick=()=>csv('算子与实测资源.csv',[['case','rank','层类别','视图','算子','签名','耗时ms',...resourceLabels.map(label=>'实测活动占比 '+label),...resourceLabels.map(label=>'实测资源时间μs '+label)],...rows.map(row=>[c.id,c.rank,kind,view,row.name,JSON.stringify(row.signature),row.duration,...(row.ratios||[null,null,null,null]),...(row.times_us||[null,null,null,null])])]);
}
