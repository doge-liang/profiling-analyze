"""Reader-facing Host/NPU metrics; legacy timing remains technical detail."""

STAGE_OVERVIEW_JS = r'''
const stageOverviewCatalog=[
 ['host_tokenizer_ns','Tokenizer','Host 侧耗时','host','tokenizer',null,'请求级文本分词耗时；每 Step 统计需要明确的 Step 归属，不能按轮数均摊。'],
 ['host_input_prepare_ns','输入准备','Host 侧耗时','host','input_prepare',null,'Host 端组织 token、位置和模型输入的阶段耗时。'],
 ['host_dispatch_ns','算子下发','Host 侧耗时','host','dispatch',null,'已关联提交 API 的线程内区间并集之和；覆盖已观测调用。'],
 ['host_output_return_ns','输出返回','Host 侧耗时','host','output_return',null,'Host 端等待、回收并整理本轮结果的阶段耗时。'],
 ['host_detokenizer_ns','Detokenizer','Host 侧耗时','host','detokenizer',null,'请求级 token 转文本耗时；每 Step 统计需要明确的 Step 归属。'],
 ['npu_target_ns','Target 模型执行时间','NPU侧耗时统计','npu','target','main','优先使用独立阶段记录；尚未分解时使用已关联 Target forward 的设备执行区间，包含内部间隙。'],
 ['npu_draft_ns','Draft 模型执行时间','NPU侧耗时统计','npu','draft','draft','优先使用独立阶段记录；尚未分解时使用已关联 Draft forward 的设备执行区间，包含内部间隙。'],
 ['npu_sampling_verify_ns','Sampling/Verify 时间','NPU侧耗时统计','npu','sampling_verify',null,'已关联 Target / Draft 采样与接受/拒绝判定的设备活动并集；角色见区间明细。历史报告可能仅覆盖 Target 的 _sample；不含 logits 投影和 Host 调用耗时。'],
 ['npu_input_prepare_ns','Input Prepare 时间','NPU侧耗时统计','npu','input_prepare',null,'NPU 端输入构造、整理及已确认输入传输的阶段耗时。'],
 ['npu_free_ns','Free 时间','NPU侧耗时统计','npu','free',null,'已导出设备任务口径：本 Step 关联活动首尾窗口，减去全 stream（含其他 Step、未归属）活动并集；须通过 task_time.csv 与 Trace 逐条核验，不等于硬件整体空闲认证。'],
];
function stageOverviewDefinitions(){return stageOverviewCatalog.map(d=>[d[0],d[1],d[6]]);}
function stageDefinition(side,stage){return stageOverviewCatalog.find(d=>d[3]===side&&d[4]===stage);}
function stageRankReport(rank){const r=array(D.rank_timing_reports).find(r=>String(r.rank_id)===String(rank));if(r)return r;return String(rank)===String(meta.rank_id)||String(rank)===String(obj(D.rank_overview).reference_rank)?D:null;}
function stageMetricForReport(report,definition,sid,rank){
 if(!definition||!sid)return {ns:null,basis:'missing'};
 const [, , ,side,stage,scope]=definition,bundle=typeof supplementaryFor==='function'?obj(supplementaryFor(rank??obj(report).rank_id??obj(obj(report).metadata).rank_id)):{};
 // Supplementary evidence is finalized after resource views may have been copied.
 // Prefer its complete stage list (including verified Free); old reports fall back.
 const records=Array.isArray(bundle.phase_samples)?bundle.phase_samples:obj(obj(report).drilldown).phase_samples,samples=array(records).filter(s=>s.step_id===sid&&s.side===side&&s.stage===stage);
 if(samples.length){const s=samples[0],n=numeric(s.duration_ns);return samples.length===1&&!['request','request_level'].includes(s.scope)&&!['request','request_level'].includes(s.measurement_level)&&['available','partial','measured'].includes(s.status)&&n!==null&&n>=0?{ns:n,basis:'stage_record',status:s.status}:{ns:null,basis:'stage_record_missing'};}
 if(!scope)return {ns:null,basis:'missing'};
 const v=array(obj(report).views).find(v=>v.selection===sid&&v.scope===scope),metric=obj(v?.metrics).duration_ns,detail=array(obj(obj(report).drilldown).steps).find(s=>s.step_id===sid&&s.scope===scope);
 let n=value(metric);if(n===null)n=numeric(detail?.duration_ns);
 if(n===null&&rank!==undefined){const s=array(rankOverviewData().samples).find(s=>String(s.rank_id)===String(rank)&&s.step_id===sid&&s.scope===scope);n=numeric(obj(s?.metrics).duration_ns);}
 return n!==null&&n>=0?{ns:n,basis:'forward_span',status:'partial'}:{ns:null,basis:'missing'};
}
function stageOverviewSamples(v,key,selectedIds=null){
 const definition=stageOverviewCatalog.find(d=>d[0]===key),data=rankOverviewData(),groups=new Map(array(data.aligned_steps).map(g=>[g.step_id,g]));
 const points=rankStepSamples(v,'duration_ns').filter(p=>selectedIds===null||selectedIds.has(p.step.step_id)).map(p=>{const members=obj(groups.get(p.step.step_id)?.rank_steps);return {step:p.step,samples:array(data.rank_ids).map(rank=>({rank_id:rank,...stageMetricForReport(stageRankReport(rank),definition,members[rank],rank)}))};});
 // Keep measured stage records and older forward spans in separate cohorts.
 const explicit=points.some(p=>p.samples.some(s=>s.basis==='stage_record'||s.basis==='stage_record_missing'));
 for(const p of points){if(explicit)for(const s of p.samples)if(s.basis==='forward_span'){s.ns=null;s.basis='incompatible_forward_span';}Object.assign(p,summarizeRankValues(p.samples));}
 return points;
}
function stageOverviewMetricTable(v){
 const parent=reset('overview-statistics'),data=rankOverviewData(),ranks=array(data.rank_ids),selected=rankStepSamples(v,'duration_ns').length;
 if(!stageOverviewCatalog.some(d=>d[0]===state.trendMetric))state.trendMetric='npu_target_ns';
 $('overview-context').textContent='统计范围：'+selected+' 个共同 Step，'+ranks.length+' 个 Rank。阶段表固定展示 Host 和 Target / Draft；每卡累计值使用同一批 Step。'+(v.selection==='overview'?'概览排除包含任一卡首轮的 Step。':'')+(data.status==='pending'?'跨 Rank 对齐待确认。':'');
 const records=stageOverviewCatalog.map(d=>{const points=stageOverviewSamples(v,d[0]);return {definition:d,points,stats:rankTableStatistics(points)};}),display=n=>n===null?'':fmt(n/1e6,4);
 const t=table(parent,['指标（点击查看趋势）','平均每 Step 耗时（ms）','每卡累计平均（ms）','单卡累计最大（ms）','单卡累计最小（ms）','有效 Rank'],records.map(({definition:d,points,stats})=>{const button=create('button',d[1],'operator-button');button.type='button';button.title=d[6];button.setAttribute('aria-pressed',String(state.trendMetric===d[0]));button.addEventListener('click',()=>{state.trendMetric=d[0];render();});return [button,display(stats.stepMean),display(stats.mean),display(stats.max),display(stats.min),data.status==='pending'?'待对齐':stats.count+' / '+ranks.length];}));
 let group=null;[...t.querySelectorAll('tbody tr')].forEach((row,i)=>{const {definition:d,stats,points}=records[i];if(group!==d[2]){group=d[2];const tr=create('tr',undefined,'overview-stage-group'),th=create('th',group);th.colSpan=6;th.setAttribute('scope','rowgroup');tr.append(th);row.before(tr);}row.dataset.metric=d[0];row.dataset.selected=String(state.trendMetric===d[0]);row.dataset.basis=[...new Set(points.flatMap(p=>p.samples.filter(s=>s.ns!==null).map(s=>s.basis)))].join(',');if(!stats.count)row.classList.add('stage-metric-missing');for(const [key,attr]of [['stepMean','step-mean'],['mean','mean'],['max','max'],['min','min']])if(stats[key]!==null)row.setAttribute('data-'+attr+'-ns',stats[key]);});
 note(parent,'缺测耗时留空。有效 Rank 指所选 Step 数据齐全的 Rank；阶段覆盖范围见指标说明。Tokenizer / Detokenizer 按请求采集，缺少 Step 归属时不计算每 Step 均值。');
 const spans=records.filter(r=>r.points.some(p=>p.samples.some(s=>s.ns!==null&&s.basis==='forward_span'))).map(r=>r.definition[1]);if(spans.length)note(parent,spans.join('、')+'：当前按已关联 forward 的设备起止时间统计，包含内部间隙；独立准备与采样耗时尚未拆分。');
 const explanation=reset('overview-metric-definitions');table(explanation,['分组','指标','说明'],stageOverviewCatalog.map(d=>[d[2],d[1],d[6]]));note(explanation,'平均每 Step 耗时 = 各有效 Rank 累计耗时之和 ÷ 有效 Rank 数 ÷ 所选 Step 数。已分解阶段与旧 forward 区间采用各自的数据集合，不混算。');
 const legacy=reset('technical-overview-statistics');table(legacy,['技术指标','平均每 Step 耗时（ms）','每卡累计平均（ms）','单卡累计最大（ms）','单卡累计最小（ms）','有效 Rank'],technicalOverviewDefinitions().map(([key,label])=>{const s=rankTableStatistics(rankStepSamples(v,key));return [label,display(s.stepMean),display(s.mean),display(s.max),display(s.min),s.count+' / '+ranks.length];}));
}
'''
