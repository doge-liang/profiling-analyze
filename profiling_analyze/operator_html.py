"""Cross-rank operator Pareto with cumulative/mean display modes."""

OPERATOR_JS = r'''
function operatorRankData(){
 if(D.rank_operators)return D.rank_operators;
 const rank=String(D.rank_overview?.reference_rank??meta.rank_id??'local');
 return {rank_ids:rankOverviewData().rank_ids,available_rank_ids:[rank],samples:views.filter(v=>v.selection!=='overview').map(v=>({rank_id:rank,step_id:v.selection,scope:v.scope,complete:v.status!=='unavailable'&&!obj(v.coverage).missing_count,operators:array(v.hotspots||v.operators)}))};
}
function operatorRankStatistics(data,overview,scope,selection,selectedIds,layer='all'){
 const ids=new Set(selectedIds),groups=array(overview.aligned_steps).filter(g=>ids.has(g.step_id)&&(selection==='overview'||g.step_id===selection)&&((!overview.selection&&selection!=='overview')||!g.excluded_from_overview));
 const selected=operatorLayerSamples(data,scope,layer),index=new Map(selected.samples.filter(s=>s.scope===scope).map(s=>[JSON.stringify([s.rank_id,s.step_id]),s])),included=new Map(),excluded=[],descriptors=new Map();
 for(const rank of array(data.rank_ids)){
  const samples=groups.map(g=>index.get(JSON.stringify([rank,obj(g.rank_steps)[rank]])));
  if(!samples.length||samples.some(s=>!s||!s.complete)){excluded.push(rank);continue;}
  const ops=new Map();
  for(const sample of samples)for(const op of array(sample.operators)){
   const key=operatorKey(op),value=ops.get(key)||{duration_ns:0,count:0};value.duration_ns+=numeric(op.duration_ns)??0;value.count+=numeric(op.count)??0;ops.set(key,value);descriptors.set(key,operatorDescriptor(op));
  }
  if(selected.divisor!==1)for(const value of ops.values()){value.duration_ns/=selected.divisor;value.count/=selected.divisor;}
  included.set(rank,ops);
 }
 const names=new Set([...included.values()].flatMap(ops=>[...ops.keys()])),rows=[];
 for(const name of names){
  const rankValues=[...included].map(([rank,ops])=>({rank_id:rank,...(ops.get(name)||{duration_ns:0,count:0})})),durations=rankValues.map(v=>v.duration_ns),total=durations.reduce((a,b)=>a+b,0);
  rows.push({...descriptors.get(name),total_ns:total,mean_ns:total/durations.length,max_ns:Math.max(...durations),min_ns:Math.min(...durations),count:rankValues.reduce((n,v)=>n+v.count,0),rank_count:durations.length,rank_values:rankValues});
 }
 rows.sort((a,b)=>b.total_ns-a.total_ns||(operatorKey(a)<operatorKey(b)?-1:operatorKey(a)>operatorKey(b)?1:0));
 const total=rows.reduce((n,r)=>n+r.total_ns,0);let cumulative=0;
 for(const row of rows){cumulative+=row.total_ns;row.share_pct=total?100*row.total_ns/total:null;row.cumulative_share_pct=total?100*cumulative/total:null;}
 return {step_count:groups.length,rank_ids:[...included.keys()],excluded_ranks:excluded,operators:rows,layer_divisor:selected.divisor};
}
function operatorLayerSamples(data,scope,layer){
 if(layer==='all')return {samples:array(data.samples),divisor:1};
 const definitions=array(data.layers?.definitions).filter(d=>scope==='model'||d.scope===scope),keys=layer==='average'?definitions.map(d=>d.id):[layer];
 if(!keys.length||(layer!=='average'&&layer!=='outside'&&!definitions.some(d=>d.id===layer)))return {samples:[],divisor:1};
 const samples=array(data.layers?.samples).filter(s=>s.scope===scope&&keys.includes(s.partition));
 if(layer!=='average')return {samples,divisor:1};
 const groups=new Map();
 for(const sample of samples){const key=JSON.stringify([sample.rank_id,sample.step_id]);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(sample);}
 return {divisor:keys.length,samples:[...groups.values()].map(parts=>{
  const ops=new Map();
  for(const part of parts)for(const row of array(part.operators)){const key=operatorKey(row),op=ops.get(key)||{...operatorDescriptor(row),duration_ns:0,count:0};op.duration_ns+=row.duration_ns;op.count+=row.count;ops.set(key,op);}
  return {rank_id:parts[0].rank_id,step_id:parts[0].step_id,scope,complete:parts.length===keys.length&&parts.every(s=>s.complete),operators:[...ops.values()]};
 })};
}
function operatorKey(op){return op.variant_id||op.name;}
function operatorDescriptor(op){return Object.fromEntries(['name','variant_id','input_shapes','input_dtypes','input_formats','output_shapes','output_dtypes','output_formats','missing_signature_fields'].filter(k=>k in op).map(k=>[k,op[k]]));}
function operatorLabel(op){return op.variant_id?op.name+' · '+(op.input_shapes||'Shape 未采集')+' / '+(op.input_dtypes||'?')+' / '+(op.input_formats||'?')+' → '+(op.output_shapes||'?')+' / '+(op.output_dtypes||'?')+' / '+(op.output_formats||'?'):op.name;}
function pareto(v,referenceOps){
 const data=operatorRankData(),definitions=array(data.layers?.definitions).filter(d=>state.scope==='model'||d.scope===state.scope);
 if(!state.paretoLayer)state.paretoLayer=params.get('operatorLayer')||'all';
 const choices=[['all','总体（含层外算子）'],...(definitions.length?[['average','平均每层（'+definitions.length+' 层）'],...definitions.map(d=>[d.id,d.scope+' 第 '+(d.layer_id+1)+' 层（模块 layer_id='+d.module_layer_id+'）']),['outside','层外 / 未归属']]:[])];
 if(!choices.some(([key])=>key===state.paretoLayer))state.paretoLayer='all';
 const selector=reset('pareto-layer');for(const [key,label] of choices){const option=create('option',label);option.value=key;selector.append(option);}selector.value=state.paretoLayer;
 const layerAverage=state.paretoLayer==='average',layerLabel=choices.find(([key])=>key===state.paretoLayer)[1];
 const layerTime=value=>ms(value)+(layerAverage?'/层':'');
 const result=operatorRankStatistics(data,rankOverviewData(),state.scope,v.selection,array(v.step_ids),state.paretoLayer);
 if(!['total','mean'].includes(state.paretoMode))state.paretoMode=params.get('operatorMode')==='mean'?'mean':'total';
 $('pareto-mode').value=state.paretoMode;
 const average=state.paretoMode==='mean',label=average?'每卡平均累计耗时':'各卡累计耗时之和',key=average?'mean_ns':'total_ns';
 $('pareto-context').textContent='统计范围：'+({model:'全部（Target + Draft）',main:'Target',draft:'Draft'})[state.scope]+' · '+layerLabel+'，'+result.step_count+' 个'+(rankOverviewData().selection?'共同有效':'所选')+' step；参与 rank '+result.rank_ids.length+' / '+array(data.rank_ids).length+'（'+(result.rank_ids.join('、')||'无')+'）。'+(result.excluded_ranks.length?'缺失或层归属、匹配不完整的 rank 不参与本次排名：'+result.excluded_ranks.join('、')+'。':'');
 $('pareto-definition').textContent=(layerAverage?'平均每层：每张卡先合计所选 '+definitions.length+' 层的同名算子耗时与调用次数，再除以 '+definitions.length+'。统计范围为所选层；分母包含该算子调用数为零的完整层。':'总体包含层内、层外算子。层序号按对应模型 forward 的执行顺序编号，从 1 开始。')+' 累计 = 所选范围各卡值之和；每卡平均 = 累计 ÷ 参与 Rank 数（保留所选 Step 的累计量）。蓝条为算子份额，绿线为累计份额，共用百分比刻度。'+(!definitions.length?' 缺少已核验的层配置，层统计暂不可用。':'');
 const parent=reset('pareto-chart'),detail=reset('pareto-rank-detail'),summary=reset('pareto-table');
 const rows=result.operators,total=rows.reduce((n,r)=>n+r[key],0);
 if(!rows.some(r=>operatorKey(r)===state.paretoOperator))state.paretoOperator=rows[0]?operatorKey(rows[0]):null;
 const choose=key=>{state.paretoOperator=key;renderCrossOperators();};
 if(!(total>0)){empty(parent,result.step_count?'没有满足共同范围和完整算子匹配条件的数据。':'当前 step 未纳入共同统计。');$('pareto-summary').textContent='当前范围无可用算子份额。';return;}
 const w=1120,left=315,right=895,h=rows.length*35+68,s=svg(parent,w,h,'多 rank 算子 '+label+' 与累计份额');
 for(const pct of [0,25,50,75,100]){const x=left+(right-left)*pct/100;shape(s,'line',{x1:x,y1:29,x2:x,y2:h-20,stroke:'#e3eaf3'});shape(s,'text',{x,y:16,'text-anchor':'middle'},pct+'%');}
 let points=[];
 rows.forEach((row,i)=>{
  const y=31+i*35,g=shape(s,'g',{'data-operator-name':row.name,'data-variant-id':row.variant_id||'','data-value-ns':row[key],'data-total-ns':row.total_ns,'data-mean-ns':row.mean_ns});selectable(g,'op',operatorKey(row),()=>choose(operatorKey(row)));
  shape(g,'rect',{x:0,y,width:w,height:33,fill:state.paretoOperator===operatorKey(row)?'#edf5ff':'transparent'});
  shape(g,'text',{x:6,y:y+21},row.name.slice(0,42));
  shape(g,'rect',{x:left,y:y+5,width:row.share_pct/100*(right-left),height:22,rx:3,fill:state.paretoOperator===operatorKey(row)?'#1557b5':'#75a3dd'});
  shape(g,'text',{x:right+14,y:y+20},layerTime(row[key])+' · '+fmt(row.share_pct)+'%');
  shape(g,'title',{},operatorLabel(row)+'；输出 '+(row.output_shapes||'?')+' / '+(row.output_dtypes||'?')+' / '+(row.output_formats||'?')+'；'+layerLabel+'；'+label+' '+layerTime(row[key])+'；算子份额 '+fmt(row.share_pct)+'%；累计份额 '+fmt(row.cumulative_share_pct)+'%；参与 rank '+row.rank_count+'；'+(layerAverage?'每层调用次数合计 ':'调用次数合计 ')+fmt(row.count,4));
  points.push((left+(right-left)*row.cumulative_share_pct/100)+','+(y+16));
 });
 shape(s,'polyline',{points:points.join(' '),fill:'none',stroke:'#008978','stroke-width':2.5,'pointer-events':'none','data-cumulative-final':rows.at(-1).cumulative_share_pct});
 for(const point of points){const [x,y]=point.split(',');shape(s,'circle',{cx:x,cy:y,r:3,fill:'#008978','pointer-events':'none'});}
 $('pareto-summary').textContent='当前显示：'+layerLabel+' · '+label+'（ms'+(layerAverage?'/层':'')+'）；共 '+rows.length+' 个算子变体（旧报告为名称汇总），总计 '+ms(total)+'。kernel 耗时按唯一匹配记录累加，并发执行的 kernel 分别计时。模型端到端耗时需按整体起止时间计算。点击条目查看各 rank 明细。';
 const chosen=rows.find(r=>operatorKey(r)===state.paretoOperator);
 if(chosen){
  detail.append(create('h3',chosen.name+' · 签名与各 Rank 明细'));
  table(detail,['签名字段','值'],['input_shapes','input_dtypes','input_formats','output_shapes','output_dtypes','output_formats','variant_id'].map(key=>[({input_shapes:'输入 Shape',input_dtypes:'输入 Dtype',input_formats:'输入 Format',output_shapes:'输出 Shape',output_dtypes:'输出 Dtype',output_formats:'输出 Format',variant_id:'变体 ID'})[key],chosen[key]??'未采集']));
  table(detail,['rank',layerAverage?'所选 step 每层平均耗时（ms/层）':'所选 step 累计耗时（ms）',layerAverage?'每层平均调用次数':'调用次数'],array(data.rank_ids).map(rank=>{const row=chosen.rank_values.find(v=>v.rank_id===rank);return ['rank '+rank,row?fmt(row.duration_ns/1e6,4):'未纳入',row?fmt(row.count,4):'未提供'];}));
  note(detail,'按名称、输入/输出 Shape、Dtype、Format 区分变体，各卡调用次数可不同。签名缺失单列为未知，不与已知签名合并。');
 }
 const unit=layerAverage?'（ms/层）':'（ms）';
 table(summary,['算子名称','各卡累计'+unit,'每卡平均'+unit,'单卡最大'+unit,'单卡最小'+unit,layerAverage?'每层调用次数合计':'调用次数合计','有效 rank'],rows.map(row=>{
  const b=create('button',row.name,'operator-button');b.title=JSON.stringify(operatorDescriptor(row));b.addEventListener('click',()=>choose(operatorKey(row)));return [b,...['total_ns','mean_ns','max_ns','min_ns'].map(k=>fmt(row[k]/1e6,4)),fmt(row.count,4),row.rank_count+' / '+array(data.rank_ids).length];
 }));
 if(D.assets?.operator_statistics_csv){const link=create('a','下载概览算子统计 CSV');link.href=D.assets.operator_statistics_csv;link.setAttribute('download','');summary.append(link);}
 if(D.assets?.operator_layer_statistics_csv){const link=create('a','下载全部层统计 CSV');link.href=D.assets.operator_layer_statistics_csv;link.setAttribute('download','');summary.append(create('p',''),link);}
}
'''
