const PMU_FIELDS=D.pmu_methodology?.fields||[];
function emptyPmu(){return PMU_FIELDS.map(()=>[0,0,0,0,0])}
function addPmu(into,values){if(!values)return;values.forEach((row,i)=>{if(!into[i])return;row.forEach((v,j)=>{into[i][j]+=v})})}
function pmuRatio(value){return value?.total_cycles>0&&value?.ratio_kernels>0?fmt(value.estimated_active_cycles/value.total_cycles*100,2)+'%':'未测量'}
function pmuOperatorRatio(op,index){const v=op.pmu?.[index];return v?.[3]>0&&v?.[4]>0?v[2]/v[3]:null}
function meanMemory(calls){
 const entries=calls.map(c=>c.resources.memory_pipeline);
 if(entries.some(m=>m?.schema_version!=='pipeline-pmu/2'))return null;
 const fields={};
 for(const def of PMU_FIELDS){
  const values=entries.map(m=>m.fields[def.key]),available=values.filter(v=>v.total_us!=null);
  const cycles=sum(values.map(v=>v.total_cycles)),numerator=sum(values.map(v=>v.estimated_active_cycles??0));
  fields[def.key]={total_us:mean(available.map(v=>v.total_us)),valid_kernels:sum(values.map(v=>v.valid_kernels)),
   valid_executions:available.length,estimated_active_cycles:numerator,total_cycles:cycles,
   ratio_kernels:sum(values.map(v=>v.ratio_kernels)),ratio:cycles?numerator/cycles:null};
 }
 return {schema_version:'pipeline-pmu/2',samples:entries.length,fields,
  eligible_kernels:sum(entries.map(m=>m.eligible_kernels)),
  excluded_boundary_kernels:sum(entries.map(m=>m.excluded_boundary_kernels)),total_ns:null};
}
function memoryTable(view){
 const m=view.memory_pipeline;if(!m||m.schema_version!=='pipeline-pmu/2')return '';
 const count=m.eligible_kernels,average=m.samples>1;
 return '<div class="memory-pipelines"><h4>PMU 流水线指标（计算与访存）</h4>'+table([
  '流水线 / 来源字段',average?'每次模型/层执行的平均时间（ms）':'累计时间（ms）',
  '活动占比（周期加权）','采集有效数据占比'
 ],PMU_FIELDS.map(def=>{const v=m.fields[def.key];return [
  esc(def.label)+`<span class="sub">${esc(def.key)}</span>`,
  ms(v.total_us==null?null:v.total_us*1000)+(average?`<span class="sub">参与平均：${v.valid_executions}/${m.samples} 次执行</span>`:''),
  pmuRatio(v)+(v.ratio_kernels!==v.valid_kernels?`<span class="sub">占比数据：${v.ratio_kernels}/${count}</span>`:''),
  `${v.valid_kernels}/${count}`
 ]}),[1,2,3])+
 '<p class="note">各行独立读取 Profiler 导出的流水线时间，不把不同流水线的时间相加，也不并入上方的墙钟耗时。活动占比以对应 AIC 或 AIV 总周期数加权，分子由已导出的比例重建，结果受原字段舍入影响。</p>'+
 `<p class="note">采集有效数据占比按“该项时间字段有数值的执行次数/纳入统计的执行次数”显示，0 计入，N/A 不计入。活动占比还要求比例有效、对应核总周期数大于 0；可用记录数不同时在占比下方单列。本范围排除了 ${m.excluded_boundary_kernels} 次跨窗口边界的执行。<a href="#pmu-methodology">计算公式与完整口径</a></p></div>`;
}
function operatorMemory(o){
 if(!o.pmu||!PMU_FIELDS.length)return '';
 return '<div class="pmu-operator"><h4>算子 PMU 流水线指标</h4>'+table([
  '流水线 / 来源字段','累计时间（ms）','平均每次有数据的执行（ms）','活动占比（周期加权）','采集有效数据占比'
 ],PMU_FIELDS.map((def,i)=>{const v=o.pmu[i],r=pmuOperatorRatio(o,i);return [
  esc(def.label)+`<span class="sub">${esc(def.key)}</span>`,v[1]?ms(v[0]*1000):'未测量',v[1]?ms(v[0]*1000/v[1]):'未测量',
  (r==null?'未测量':fmt(r*100,2)+'%')+(v[4]!==v[1]?`<span class="sub">占比数据：${v[4]}/${o.count}</span>`:''),`${v[1]}/${o.count}`
 ]}),[1,2,3,4])+'<p class="note">按当前算子签名和所选执行范围统计。每条流水线单独累加时间；平均时间只除以该字段有数据的执行次数。活动占比使用匹配的核周期数，不使用算子墙钟耗时；比例和周期数缺少任一项时，该记录不参与占比分子、分母。<a href="#pmu-methodology">PMU 计算方法</a></p></div>';
}
function pmuMethodology(){
 const host=$('pmu-methodology');if(!host)return;
 const formulas=[
  ['同一流水线的时间合计',String.raw`T_p=\sum_{j\in V_p}t_{p,j}`],
  ['模型/层的平均流水线时间',String.raw`\overline{T_p}=\frac{\sum_{s\in S_p}T_{p,s}}{|S_p|}`],
  ['活动占比（周期加权，近似）',String.raw`R_p\approx\frac{\sum_{j\in Q_p}r_{p,j}C_{c,j}}{\sum_{j\in Q_p}C_{c,j}}\times100\%`]
 ];
 host.innerHTML=table(['统计项','计算方法'],formulas.map(([label,tex])=>[label,mfuMath(tex)]))+
 '<p>每条流水线独立统计。时间直接取自 <code>kernel_details.csv</code> 的 <code>*_time(us)</code>，显示时换算成 ms，不按标称频率重新换算。AIC MAC、MTE1、MTE2、MTE3、Fixpipe 使用 <code>aic_total_cycles</code>；AIV Vector、MTE2、MTE3 使用 <code>aiv_total_cycles</code>。</p>'+
 '<p>公式中的 p 表示某一条流水线，j 表示一次设备端算子执行，s 表示一次模型/层执行；c 表示该流水线所属的 AIC 或 AIV。V 为该项时间有数值的记录，S 为至少含一条该项时间记录的模型/层执行，Q 为比例与对应核周期数均可用的记录。时间字段的 0 是有效数据；空值、N/A、非数值、负值和无穷值排除。活动占比要求导出比例在 0–1 内、对应总周期数为正整数；零周期表示该核没有可用的占比分母，不记成 0% 样本。</p>'+
 '<p>本次数据没有逐流水线的原始指令周期计数，因此用导出的比例 r 乘对应总周期数 C 重建分子。该方法是对官方单项定义的加权汇总，结果会受原始比例舍入影响。跨算子、Step 汇总时先累加配对的分子和分母，不平均百分比；AIC 与 AIV 分开。算子详情的平均时间按有该项数据的算子执行次数计算；模型/层表按有该项数据的模型/层执行次数计算。</p>'+
 '<p>Step 表只纳入完整落在本 Rank 观察窗口内、且已与 CSV 对应的任务；模型/层表按已确认的任务归属选择记录，不因时间相交就并入其他模型。计数列保持 <code>867/873</code> 这样的格式，数值随指标和筛选范围变化。字段缺失不会补零，也不会为了计算占比引入另一组记录。</p>'+
 '<p>流水线可以并行。各项 PMU 时间不构成互斥的总耗时分解，不能相加当作访存墙钟耗时，也不代表 HBM 带宽或整卡利用率。原报告的四项 MTE 时间合计及其相对算子耗时百分比已移除。算子资源贡献图按单条流水线分别比较导出时间，热力图按同一条流水线的周期加权活动占比着色。</p>'+
 '<p><a href="pmu_methodology.json">PMU 计算口径与来源 JSON</a>'+(D.pmu_validation_path?' · <a href="'+esc(D.pmu_validation_path)+'">本次重算核验记录</a>':'')+'</p>'+
 '<p>参考：'+(D.pmu_methodology?.sources||[]).map(s=>'<a href="'+esc(s.url)+'" target="_blank" rel="noopener">'+esc(s.title)+'</a>').join(' · ')+'</p>';
}
