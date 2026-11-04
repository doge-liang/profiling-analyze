const MFU_KEYS=['flops_low','flops_high','normalized_ns_low','normalized_ns_high','kernel_count','kernel_time_ns','matrix_count','matrix_time_ns','covered_count','covered_time_ns','shape_count','scenario_count','flops_only_count','known_flops_low','known_flops_high'];
function emptyMfu(){return Object.fromEntries([...MFU_KEYS,'duration_ns'].map(k=>[k,0]))}
function sumMfu(values){const result=emptyMfu();for(const value of values){if(!value)continue;for(const key of [...MFU_KEYS,'duration_ns'])result[key]+=Number(value[key]||0)}return result}
function mfuRange(low,high,scale=1,digits=2){if(low==null||high==null)return '暂不可估';return Math.abs(high-low)<1e-9?fmt(low/scale,digits):fmt(low/scale,digits)+'–'+fmt(high/scale,digits)}
function mfuValue(value){return value?.covered_count&&value.duration_ns>0?mfuRange(value.normalized_ns_low*100/value.duration_ns,value.normalized_ns_high*100/value.duration_ns)+'%':'暂不可估'}
function mfuCoverage(value){return !value?.matrix_time_ns?'暂无可用于 MFU 估算的矩阵数据':'矩阵 Kernel 耗时覆盖率 '+pct(value.covered_time_ns,value.matrix_time_ns)+(value.scenario_count?'；含 MoE 配置场景':'；Shape 公式')}
function addKernelMfu(into,value,count,time){
 into.kernel_count+=count;into.kernel_time_ns+=time;into.duration_ns+=time;
 if(!value)return;
 if(value.matrix){into.matrix_count+=count;into.matrix_time_ns+=time}
 if(value.flops_low!=null){into.known_flops_low+=value.flops_low*count;into.known_flops_high+=value.flops_high*count}
 if(value.normalized_ns_low!=null){for(const key of MFU_KEYS.slice(0,4))into[key]+=value[key]*count;into.covered_count+=count;into.covered_time_ns+=time;into[value.basis==='model_scenario'?'scenario_count':'shape_count']+=count}
 else if(value.flops_low!=null)into.flops_only_count+=count;
}
function operatorMfuCell(op){
 if(op.mfu?.covered_count)return mfuValue(op.mfu)+`<span class="sub">${op.mfu.scenario_count?'配置场景估算':'Shape 估算'}</span>`;
 if(op.mfu?.matrix_count)return op.mfu.known_flops_high?'峰值待定':'参数不足';
 return currentRank.variants[op.id].category==='compute'?'范围外':'不适用';
}
function mfuScopeHtml(value){
 if(!value)return '';
 return '<div class="mfu-scope"><h4>矩阵部分的 MFU 估算</h4>'+table(['指标','当前范围'],[
  ['MFU 估算',mfuValue(value)],['可估算的矩阵计算量（GFLOPs）',mfuRange(value.known_flops_low,value.known_flops_high,1e9,3)],
  ['按精度峰值折算的理论计算时间（ms）',value.covered_count?mfuRange(value.normalized_ns_low,value.normalized_ns_high,NS,4):'暂不可估'],
  ['设备侧观察时长（ms）',ms(value.duration_ns)],['纳入 MFU 估算的 Kernel 数 / 模型 Kernel 总数',fmt(value.covered_count,0)+' / '+fmt(value.kernel_count,0)],
  ['矩阵 Kernel 耗时覆盖率',pct(value.covered_time_ns,value.matrix_time_ns)],['模型 Kernel 耗时覆盖率',pct(value.covered_time_ns,value.kernel_time_ns)]
 ],[1])+'<p class="note">先将各算子的 FLOPs 除以对应精度峰值，累加后再除以所选范围的设备耗时；不对算子百分比求平均或求和。覆盖率按 Kernel 累计耗时计算，不按 FLOPs 计算。估算未包含 Attention、非矩阵运算及精度映射未确定的部分。MoE 区间来自满 Batch 和 mask 假设，不代表实测范围或置信区间。</p></div>';
}
function operatorMfuDetails(op){
 const variant=currentRank.variants[op.id],estimates=op.estimateKeys.map(key=>variant.mfu_estimates?.[key]).filter(Boolean);
 if(!estimates.some(e=>e.matrix))return '<p class="note">当前只估算矩阵主体，该算子不适用矩阵峰值公式。</p>';
 const labels={invalid_signature:'矩阵维度或布局未通过检查',precision_peak_unknown:'计算精度的 Cube 峰值未确定',fp32_mode_unknown:'仅凭 FP32 存储 dtype 无法判断是否采用 TF32 计算',group_rows_unknown:'有效分组行数未知；缓冲区 Shape 仅表示容量',group_scenario_unavailable:'本次分组矩阵场景条件未满足'};
 const rows=estimates.map(e=>[
  e.basis==='model_scenario'?'模型配置场景':e.basis==='execution_shape'?'执行 Shape':'待估算',
  esc(e.formula||'—'),'<code style="white-space:normal;overflow-wrap:anywhere">'+Object.entries(e.parameters).map(([k,v])=>esc(k)+'='+esc(v)).join('<br>')+'</code>',
  e.flops_low==null?'暂不可估':mfuRange(e.flops_low,e.flops_high,1e9,3),
  e.peak_tflops==null?'未确定':esc(e.compute_dtype)+' / '+fmt(e.peak_tflops,0)+' TFLOPS',
  esc(labels[e.reason]||e.precision_basis||'按输入的计算精度选择峰值；输出 dtype 不代表乘法精度')
 ]);
 return '<h4>算子 MFU 估算与公式</h4><p>'+mfuValue(op.mfu)+'；以当前算子的累计执行时间为分母。</p>'+table(['依据','公式','参数','每次调用的计算量（GFLOPs）','Cube 峰值','说明'],rows,[3,4])+
  '<p class="note">一次乘加计 2 FLOPs。这里只计算矩阵主体，量化、转换和融合辅助操作不重复计入；矩阵输入容量不能代替 GMM 的有效行数。算子与整轮模型的利用率分别使用各自范围的耗时作分母。</p>';
}
function mfuMath(tex){
 return window.katex?katex.renderToString(tex,{throwOnError:true,displayMode:false}):'<code>'+esc(tex)+'</code>';
}
function mfuAssumptionHtml(text){
 const wording={
  '沿用已确认的每 DP Batch 测算值；假设各 DP 在被选周期均为该满 Batch':'按已确认的每 DP Batch 值测算，假设所选周期内各 DP 均达到该 Batch。',
  'force-EPLB 源码 topK=EP 的轮转分配使每个有效 token 向每个 EP Rank 分配一次':'force-EPLB 源码在 topK=EP 时采用轮转分配，每个有效 token 向每个 EP Rank 分配一次。',
  '专家按连续块部署、无冗余专家或动态重排；权重组数必须与专家数/EP一致':'假设专家按连续块部署，没有冗余专家或动态重排；权重组数须等于专家数除以 EP。',
  '两端场景分别采用 B×q 个有效位置与全部图执行位置；不是实测 mask 或置信区间':'区间两端分别按 B×q 个有效位置和全部图执行位置估算。两者均为假设，不代表实测 mask 或置信区间。',
  'A8W4 参考实现把 W4 展开为 xType 后进入 Cube，使用官方 FP8 Cube 峰值；未认证部署二进制选路':'A8W4 参考实现先将 W4 展开为 xType，再交给 Cube 计算，因此采用官方 FP8 Cube 峰值；本次部署的二进制是否走该路径尚未验证。'
 };
 return esc(wording[text]||text).replaceAll('B×q',mfuMath(String.raw`B\cdot q`)).replaceAll('topK=EP',mfuMath(String.raw`\mathrm{topK}=\mathrm{EP}`));
}
function mfuMethodology(){
 const host=$('mfu-methodology');if(!host)return;
 const assumptions=D.mfu_context?.assumptions||[];
 host.innerHTML=table(['计算项','公式'],[
 ['矩阵',mfuMath(String.raw`F=2MNK`)],
 ['批量矩阵',mfuMath(String.raw`F=2BMNK`)],
 ['分组矩阵',mfuMath(String.raw`F=2\sum_g M_gN_gK_g`)],
 ['混合精度 MFU 估算',mfuMath(String.raw`\widehat{\mathrm{MFU}}=\frac{\displaystyle\sum_i\frac{F_i}{P_i}}{T}`)]
 ])+'<p>'+mfuMath(String.raw`P_i`)+' 使用每 NPU 的对应精度 Cube 峰值；'+mfuMath('F_i')+' 为对应矩阵计算量，'+mfuMath('T')+' 为同一统计范围的观察时长。计算量、峰值算力和时间分别换算为 FLOPs、FLOP/s 和秒，再计算比值并以百分比显示。Shape 包含图执行的 padding，因此算出的 FLOPs 不等于有效 token 的计算量。本指标仅估算已关联的矩阵部分，不代表全模型实测 MFU。</p>'+
 '<p>总览只纳入 Target 和 Draft 均完整的周期，各 Rank 分别统计。分子和分母各自累计，结果不再乘卡数。观察时长包含空闲和通信时间；模型、层、算子的细分统计分别使用各自范围的耗时。未确定项单独列出，缺失项不按零值处理，超过 100% 的估算值也原样保留。</p>'+
 (assumptions.length?'<p>本次 MoE 场景依据：</p><ul>'+assumptions.map(x=>'<li>'+mfuAssumptionHtml(x)+'</li>').join('')+'</ul>':'<p>当前仅使用已支持的 Shape 公式。需要有效分组参数的算子单独列出。</p>')+
 (D.mfu_source?'<p><a href="'+esc(D.mfu_source)+'">完整估算、公式参数、覆盖率与来源</a> · <a href="mfu_validation.json">原始数值与任务归属一致性核验</a></p>':'');
}
