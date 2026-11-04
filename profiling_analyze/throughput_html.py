"""Explicit acceptance-rate scenarios, separate from measured serving throughput."""

THROUGHPUT_HTML = r'''<div id="speculative-throughput"><h3>MTP 接受率与吞吐测算</h3>
<p class="note">整体接受率 r = 接受的草稿 token 数 / 草稿 token 数。优先使用同次运行、同一窗口的 spec_decode_num_accepted_tokens_total、spec_decode_num_draft_tokens_total 和 spec_decode_num_drafts_total 增量。Mean acceptance length 已包含额外输出 token，不能再加 1；第一位置接受率不能代替整体接受率。</p>
<label>整体接受率测算假设（%） <input id="mtp-acceptance-assumption" type="number" min="0" max="100" step="any" placeholder="未提供" aria-describedby="mtp-throughput-basis"></label>
<p id="mtp-throughput-basis" class="note"></p><div id="mtp-throughput-table"></div>
<p class="note">这里按稳定 Batch、每轮均生成配置数量的草稿 token、每条序列额外输出 1 token 测算。时间取相邻 canonical output 的完成间隔；只连接当前范围内原本相邻、同 Host 时钟已确认的 Step。异步执行的单轮耗时、NPU 模型跨度不能直接代替输出节拍。本表是 Decode 稳态测算，不是客户端实测吞吐或 TPOT；不含请求排队、首 token、网络传输与结束截断。当前未自动接入实测接受率，输入框仅表示用户测算假设。</p></div>'''

THROUGHPUT_JS = r'''
// BEGIN_SPECULATIVE_THROUGHPUT
function mtpCadence(steps,selected){
 const ids=new Set(selected.map(s=>s.step_id)),ordered=[...steps].sort((a,b)=>{const x=BigInt(a.execute_start_ns),y=BigInt(b.execute_start_ns);return x<y?-1:x>y?1:0;}),pairs=[];
 for(let i=1;i<ordered.length;i++){
  const a=ordered[i-1],b=ordered[i];if(!ids.has(a.step_id)||!ids.has(b.step_id))continue;
  if([a,b].some(s=>s.host_duration_reason!=='same_host_pid_canonical_output_link'||s.host_duration_ns==null||!Number.isSafeInteger(Number(s.host_duration_ns))||Number(s.host_duration_ns)<0))continue;
  const start=BigInt(a.execute_start_ns)+BigInt(a.host_duration_ns),end=BigInt(b.execute_start_ns)+BigInt(b.host_duration_ns);
  if(end<=start)continue;
  pairs.push({from:a.step_id,to:b.step_id,duration_ns:Number(end-start)});
 }
 const total=pairs.reduce((n,p)=>n+p.duration_ns,0);
 return {pairs,total_ns:total,mean_ns:pairs.length?total/pairs.length:null};
}
function renderMTPThroughput(){
 const input=$('mtp-acceptance-assumption');if(!input)return;
 const c=obj(D.test_conditions),spec=obj(c.speculation),run=obj(D.parameters),workload=obj(c.workload),deployment=obj(c.deployment);
 const confirmed=spec.acceptance_rate_assumption??(input.dataset.confirmedRate===undefined?null:Number(input.dataset.confirmedRate));
 const hasConfirmed=typeof confirmed==='number'&&Number.isFinite(confirmed)&&confirmed>=0&&confirmed<=1;
 if(!input.dataset.wired){input.dataset.wired='1';if(hasConfirmed)input.value=String(confirmed*100);input.addEventListener('input',renderMTPThroughput);}
 const k=Number(spec.num_speculative_tokens??obj(run['--speculative-config']).num_speculative_tokens),batch=Number(workload.batch_size??obj(meta.batch_size).value),scope=workload.batch_scope??obj(meta.batch_size).scope;
 const singleRankDP=Number(deployment.tp??run['--tensor-parallel-size'])===1&&Number(deployment.pp??run['--pipeline-parallel-size'])===1;
 const configured=singleRankDP&&spec.enabled!==false&&Number.isInteger(k)&&k>0&&Number.isInteger(batch)&&batch>0&&/每\s*DP|^per_dp$/i.test(String(scope||''));
 const raw=input.value.trim(),r=raw===''?null:Number(raw)/100,valid=r!==null&&Number.isFinite(r)&&r>=0&&r<=1,neff=valid?1+k*r:null;
 input.setAttribute('aria-invalid',String(raw!==''&&!valid||input.validity.badInput));
 const root=reset('mtp-throughput-table'),basis=$('mtp-throughput-basis');
 if(!configured){basis.textContent='需确认候选 token 数、每 DP Batch 作用范围及 TP=PP=1 后才能按 Rank 测算；跨卡 DP 需先去重同一批请求。';return;}
 basis.textContent='候选 token 数 K='+k+'；每 DP Batch='+batch+'（分析假设）。N_eff = 1 + '+k+' × r；TPOT = 输出完成间隔 / N_eff；吞吐 = '+batch+' × N_eff / 输出完成间隔（秒）。'+(valid?'当前假设 r='+fmt(r*100)+'%，N_eff='+fmt(neff)+' token/序列/轮。':'接受率尚未提供，数值结果留空；下表保留关于 r 的公式。');
 if(valid)basis.textContent+=(hasConfirmed&&r===confirmed?'接受率来源：用户确认的估算假设，非实测。':'接受率来源：页面临时测算假设，非实测。');
 const rows=[],coefficients=[];let observed=0;
 for(const report of structureRanks()){
  const cadence=mtpCadence(array(report.steps),overviewLocalSteps(report)),coefficient=cadence.mean_ns?batch*1e9/cadence.mean_ns:null;
  if(coefficient!==null){coefficients.push(coefficient);observed++;}
  rows.push(['Rank '+report.rank_id,cadence.pairs.length,cadence.mean_ns===null?'未提供':fmt(cadence.mean_ns/1e6),coefficient===null?'未提供':fmt(coefficient)+' × (1 + '+k+'r)',valid&&coefficient!==null?fmt(cadence.mean_ns/1e6/neff):'未测算',valid&&coefficient!==null?fmt(coefficient*neff):'未测算']);
 }
 const all=structureRanks().length,total=coefficients.reduce((a,b)=>a+b,0),complete=observed===all&&observed>0;
 rows.push(['已采集 '+all+' 个 DP 的速率之和',observed+' / '+all,'—',complete?fmt(total)+' × (1 + '+k+'r)':'覆盖不足', '—',complete&&valid?fmt(total*neff):'未测算']);
 const global=Number(deployment.dp??run['--data-parallel-size']);
 if(complete&&Number.isInteger(global)&&global>observed)rows.push(['全局 '+global+' DP 外推（假设未采集 DP 同速率）','外推','—',fmt(total*global/observed)+' × (1 + '+k+'r)','—',valid?fmt(total*global/observed*neff):'未测算']);
 table(root,['范围','有效相邻间隔数 / 覆盖','输出完成间隔均值（ms）','吞吐公式（token/s）','估算 TPOT（ms/token）','估算吞吐（token/s）'],rows);
}
// END_SPECULATIVE_THROUGHPUT
'''
