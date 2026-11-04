"""Readable metric summaries; retain source records in expandable details."""

METRIC_JS = r'''
const metricDescriptions={
 duration_ns:['执行时延与间隙','设备侧执行耗时','mean','逐 step 计算最晚结束减最早开始，再取平均。'],
 busy_ns:['执行时延与间隙','设备活动时间','mean','逐 step 合并重叠的设备事件区间，再对总时长取平均。'],
 gap_ns:['执行时延与间隙','设备事件间隙','mean','逐 step 计算执行耗时减设备活动时间，再取平均。间隙内的设备活动需结合完整时间线核实。'],
 host_duration_ns:['执行时延与间隙','Host侧耗时','mean','同一 Host 进程内，关联 output 结束减 execute 开始，再取平均。'],
 main_to_draft_gap_ns:['执行时延与间隙','main→draft 间隔','mean','同一设备时钟内，逐 step 计算 max(0, draft 开始 − main 结束)，再取平均。多次 forward 使用阶段整体边界。'],
 main_internal_gap_ns:['执行时延与间隙','main 内部间隙','mean','逐 step 计算 main 执行耗时减 main 设备活动时间，再取平均。'],
 draft_internal_gap_ns:['执行时延与间隙','draft 内部间隙','mean','逐 step 计算 draft 执行耗时减 draft 设备活动时间，再取平均。'],
 communication_union_ns:['通信','通信时间','sum','逐 step 合并同一设备时钟内的通信区间，再累计各 step 时长。'],
 communication_overlap_ns:['通信','计算与通信重叠时间','sum','逐 step 计算计算区间与通信区间的交集，再累计各 step 时长。'],
 communication_pct:['通信','通信时间占比','ratio','累计通信时间 ÷ 累计设备侧执行耗时 × 100%。'],
 compute_estimate_pct:['资源估算','计算工作量占规格比例','ratio','Σ（kernel FLOPs ÷ 对应精度算力峰值）÷ 累计设备侧执行耗时 × 100%。覆盖已支持算子；MFU 需完整工作量。'],
 logical_read_bytes:['资源估算','逻辑读取量','sum','累计已支持且唯一匹配的 kernel 逻辑读取字节数。'],
 logical_write_bytes:['资源估算','逻辑写入量','sum','累计已支持且唯一匹配的 kernel 逻辑写入字节数。'],
 logical_bandwidth_bytes_s:['资源估算','逻辑读写速率','rate','同时具有读、写估计的 kernel 逻辑字节总量 ÷ 累计设备侧执行耗时。实际 HBM 流量需通过计数器测量。'],
 logical_bandwidth_pct:['资源估算','逻辑读写速率占 HBM 规格比例','hardware_ratio','逻辑读写速率 ÷ 配置的 HBM 带宽 × 100%。实际 HBM 利用率需采集实测流量。'],
 mfu_pct:['其他指标','MFU','ratio','需要完整算子工作量、精度匹配与计数器覆盖数据。'],
 network_bandwidth_bytes_s:['其他指标','实测网络带宽','rate','需要实际传输字节数及对应的测量时间窗口。'],
 actual_hbm_bandwidth_bytes_s:['其他指标','实测 HBM 带宽','rate','需要 HBM 流量计数器及对应的测量时间窗口。'],
 token_throughput:['其他指标','Token 吞吐率','rate','需要实际输出 token 数及对应的端到端时间窗口。'],
};
function summaryMetricValue(metric){
 const m=obj(metric),n=numeric(m.value),unit=m.unit;
 if(n===null)return m.status==='not_applicable'?'不适用':'未测量';
 const bytes=['byte','bytes','B'].includes(unit),rate=['byte/s','bytes/s','bytes_s','B/s'].includes(unit);
 if(bytes||rate){
  const units=rate?['B/s','KB/s','MB/s','GB/s','TB/s']:['B','KB','MB','GB','TB'];
  let index=0;while(index<units.length-1&&Math.abs(n)>=1000**(index+1))index++;
  return fmt(n/1000**index,4)+' '+units[index];
 }
 return metricText(m);
}
function summaryMetricBasis(key,metric){
 const m=obj(metric),d=obj(m.denominator),coverage=obj(m.coverage),definition=metricDescriptions[key];
 const kind=definition?.[2],lines=[];
 if(kind==='mean'){
  const count=['observed_step_count','observed_host_step_count','eligible_step_count'].includes(d.kind)?numeric(d.value):numeric(coverage.observed_step_count);
  lines.push('轮均值 · 分母：'+(count===null?'有效 step 数未提供':fmt(count,0)+' 个有效 step'));
 }else if(kind==='sum')lines.push('累计值 · 无需分母');
 else if(kind==='hardware_ratio')lines.push('比例 · 分母：'+(d.kind==='hardware_hbm_bandwidth'?summaryMetricValue({value:d.value,unit:d.unit}):'未提供')+'（HBM 规格带宽）');
 else if(['compute_estimate_pct','logical_bandwidth_bytes_s','communication_pct'].includes(key)){
  const denominator=d.kind==='sum_per_step_scope_spans'&&d.unit==='ns'?numeric(d.value):numeric(m.denominator_ns);
  lines.push((kind==='rate'?'速率':'比例')+' · 分母：'+(denominator===null?'累计设备侧执行耗时未提供':ms(denominator)+'（累计设备侧执行耗时）'));
 }else lines.push('统计方式见原始记录');
 if(kind!=='mean'&&numeric(coverage.covered_count)!==null&&numeric(coverage.total_count)!==null)
  lines.push('kernel 覆盖：'+fmt(coverage.covered_count,0)+' / '+fmt(coverage.total_count,0)+'（按记录数）');
 else if(numeric(coverage.selected_step_count)!==null){
  const count=numeric(coverage.eligible_step_count)??numeric(coverage.observed_step_count);
  if(count!==null)lines.push('有效 step：'+fmt(count,0)+' / '+fmt(coverage.selected_step_count,0));
 }
 return lines;
}
function summaryMetricSource(metric){
 const m=obj(metric),names={measured:'实测',trace:'Trace 记录',estimated:'估算',estimated_supported_subset:'已支持算子估算',unavailable:'未提供',configuration:'配置',configured:'配置',assumed:'假设'};
 const source=names[m.source_type]||m.source_type||'来源未提供',stateLabel=status(m.status);
 return [...new Set([source,stateLabel])].join(' · ');
}
function metricSummary(parent,view){
 const entries=Object.entries(obj(view.metrics)).filter(([,m])=>m&&typeof m==='object');
 if(!entries.length)return;
 const section=create('div',undefined,'metric-summary');section.id='current-metrics';parent.append(section);
 section.append(create('h3','当前指标'));
 note(section,'数据范围：'+text(meta.rank_id)+' · '+scopeLabel(state.scope)+' · '+(view.selection==='overview'?'概览（排除首轮）':view.selection)+'。均值、累计值和比例分别列示，GB、TB 使用十进制单位。展开“原始记录”核对公式与分母。');
 const groups=new Map(),missing=[];
 for(const [key,m]of entries){
  if(numeric(m.value)===null){missing.push([key,m]);continue;}
  const group=metricDescriptions[key]?.[0]||'其他指标';
  if(!groups.has(group))groups.set(group,[]);groups.get(group).push([key,m]);
 }
 function draw(target,rows,unavailable=false){
  table(target,['指标','当前值',unavailable?'所需数据 / 说明':'统计方式 / 分母','来源 / 状态'],rows.map(([key,m])=>{
   const definition=metricDescriptions[key],label=create('strong',definition?.[1]||key);
   const result=create('span',summaryMetricValue(m),'metric-value'),explanation=create('div');
   if(!unavailable)for(const line of summaryMetricBasis(key,m))explanation.append(create('div',line,'metric-basis'));
   note(explanation,definition?.[3]||m.formula||'未提供计算说明');
   const source=create('span',summaryMetricSource(m),'tag'+(/^estimated/.test(m.source_type||'')?' estimate':m.source_type==='measured'?' measured':''));
   details(explanation,'原始记录',{...m,field:key});
   return [label,result,explanation,source];
  }));
 }
 for(const group of ['执行时延与间隙','通信','资源估算','其他指标']){
  if(!groups.has(group))continue;
  section.append(create('h4',group));draw(section,groups.get(group));
 }
 if(missing.length){
  const panel=create('details');panel.id='unmeasured-metrics';panel.append(create('summary','未测量或不适用指标（'+missing.length+'）'));
  draw(panel,missing,true);section.append(panel);
 }
}
'''
