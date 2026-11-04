"""User-visible speculative decoding scenarios; never measured serving metrics."""
import json
import math
from pathlib import Path


def estimate(s,r,itl_round_ms,batch=None,target_tpot_ms=None):
    checks=[('S',s,lambda x:x>=0 and float(x).is_integer()),
            ('r',r,lambda x:0<=x<=1),('ITL_round',itl_round_ms,lambda x:x>0),
            ('A',batch,lambda x:x>0 and float(x).is_integer()),('x',target_tpot_ms,lambda x:x>0)]
    for name,value,valid in checks:
        if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or not valid(value)):
            raise ValueError('Invalid scenario input: '+name)
    neff=1+s*r if s is not None and r is not None else None
    tpot=itl_round_ms/neff if itl_round_ms is not None and neff is not None else None
    coefficient=1000*neff/itl_round_ms if itl_round_ms is not None and neff is not None else None
    limit=neff*target_tpot_ms if neff is not None and target_tpot_ms is not None else None
    return dict(n_eff=neff,tpot_ms=tpot,throughput_tokens_s=coefficient*batch if coefficient is not None and batch is not None else None,
                throughput_per_batch=coefficient,max_round_interval_ms=limit,
                meets_target=itl_round_ms<=limit if itl_round_ms is not None and limit is not None else None,
                target_min_throughput=1000*batch/target_tpot_ms if batch is not None and target_tpot_ms is not None else None)


def scenario_defaults(conditions):
    spec=conditions.get('speculation',{})
    s=spec.get('num_speculative_tokens')
    r=spec.get('acceptance_rate_assumption')
    return dict(s=s if type(s) is int and s>=0 else 8,
                r=r if type(r) in (int,float) and 0<=r<=1 else .6,
                batch=None,target_tpot_ms=None,time_source='target_start_interval_proxy',
                s_source='运行配置' if type(s) is int and s>=0 else '公式示例假设，实际候选数未确认',
                r_source='用户确认的估算假设' if type(r) in (int,float) and 0<=r<=1 else '公式示例假设，非实测接受率',
                policy='S is draft tokens per request per round, excluding the extra output token; no Draft-layer substitution')


def export_scenario(conditions,overview,directory):
    defaults=scenario_defaults(conditions)
    ns=overview['cadence']['mean']
    ms=ns/1e6 if ns is not None else None
    result=dict(schema_version='device-speculation-scenario/1',defaults=defaults,
                timing=dict(source='Target forward start interval; device-side proxy',itl_round_ms=ms,pairs=overview['cadence']['count']),
                estimate=estimate(defaults['s'],defaults['r'],ms),
                measured=False,scope=overview['scope'],
                assumptions=['Fixed S draft tokens plus one extra output token per sequence per round',
                             'r is accepted draft token count divided by generated draft token count',
                             'Stable Batch; ITL_round must correspond to the same Batch scope',
                             'Device cadence is not request-output completion cadence; no cluster throughput sum'])
    (Path(directory)/'speculation_scenario.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return defaults


SCENARIO_CSS=r'''
.device-report .scenario-equation{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:8px 0}.device-report .scenario-equation+.scenario-equation{border-top:1px solid #e5eaf0}.device-report .scenario-equation-math{min-width:0;max-width:100%;overflow:visible;padding:4px 0}.device-report .scenario-equation .katex-display{margin:0;text-align:left}.device-report .scenario-equation .katex{font-size:1.13em}.device-report .scenario-equation-unit{font-size:12px;color:var(--muted)}

.device-report #scenario-itl{width:146px}
.device-report .scenario-inputs{display:flex;gap:12px 20px;flex-wrap:wrap;align-items:center;margin:12px 0;padding:12px;background:#f5f8fc;border-radius:7px}.device-report .scenario-inputs label{display:flex;align-items:center;gap:7px;max-width:100%}.device-report .scenario-inputs input{width:92px;padding:6px;border:1px solid #bdccdd;border-radius:6px;font:inherit}.device-report .scenario-inputs select{max-width:100%;padding:6px;border:1px solid #bdccdd;border-radius:6px;font:inherit}.device-report .scenario-inputs input[readonly]{background:#edf1f6;color:var(--muted)}.device-report .scenario-error{color:#9b2525}.device-report .scenario-formula{font-size:15px;line-height:2.1;padding:10px 14px;background:#f7f9fc;border:1px solid var(--line);border-radius:7px}.device-report #scenario-results td:nth-child(2){font-variant-numeric:tabular-nums;font-weight:650;white-space:nowrap}
'''

SCENARIO_HTML=r'''
<h3>投机解码 TPOT 与吞吐量估算</h3>
<p class="note">S 为每请求每轮草稿 token 数，不含额外输出的 1 个 token；r 为草稿 token 的整体接受率。未提供对应配置时，以 S=8、r=0.6 作为公式示例输入。该 S 与 Draft 层数、含额外 token 的投机步数分别记录。</p>
<div class="scenario-inputs">
 <label>S：草稿 token 数 <input id="scenario-s" type="number" min="0" step="1"></label>
 <label>r：整体接受率 <input id="scenario-r" type="number" min="0" max="1" step="0.01"></label>
 <label>A：batch size <input id="scenario-a" type="number" min="1" step="1" placeholder="未提供"></label>
 <label>A 作用范围 <select id="scenario-batch-scope"><option value="batch">当前 Batch</option><option value="per_dp">每 DP 实例</option></select></label>
 <label>x：目标平均 TPOT <input id="scenario-x" type="number" min="0" step="any" placeholder="未提供">ms/token</label>
</div>
<div class="scenario-inputs"><label><span>ITL<sub>round</sub> 来源</span> <select id="scenario-time-source"><option value="proxy">Target forward 启动间隔（设备侧代理）</option><option value="manual">手动输入每轮耗时 / 输出间隔</option></select></label><label><span>ITL<sub>round</sub></span> <input id="scenario-itl" type="number" min="0" step="any" readonly>ms</label></div>
<p id="scenario-basis" class="note"></p><p id="scenario-error" class="scenario-error" role="status"></p>
<div id="scenario-formulas" class="scenario-formula"></div><div id="scenario-results" class="table-wrap"></div>
<details><summary>公式条件、单位与结果来源</summary><p>固定每轮生成 S 个草稿 token，并额外输出 1 个 token 时：N<sub>eff</sub>=1+S×r，TPOT=ITL<sub>round</sub>/N<sub>eff</sub>。若 x 的单位为 ms/token，则目标约束为 ITL<sub>round</sub>≤N<sub>eff</sub>×x；在等号处刚好达到目标。</p><p>吞吐量≈1000×A×N<sub>eff</sub>/ITL<sub>round</sub>（token/s，ITL 单位 ms）。A 不直接进入 TPOT 公式；更换 Batch 或草稿 token 数 S 时，应使用对应配置的每轮间隔。结果按输入的 Batch 范围计算，不按采集 Rank 数相乘。</p><p>r=接受草稿 token 总数/生成草稿 token 总数。首位置接受概率不能替代整体接受率；实测 Mean acceptance length 若已包含额外输出 token，可直接作为 N<sub>eff</sub>，无需再加 1。当前计算采用固定步长和稳态 Batch 假设，EOS、截断或动态候选长度需使用实际输出计数。</p><p>设备侧 Target 启动间隔只能作为代理。多 Rank 时使用所选间隔样本的汇总均值，表示代表性 Batch 场景。请求级估算应使用同范围的每轮结果输出间隔及接受率测量。缺少 A 时保留符号吞吐公式；所有结果均标为假设估算，原始业务实测指标继续保留未测量状态。</p><p><a href="speculation_scenario.json">默认估算场景与公式来源</a></p></details>
'''

SCENARIO_JS=r'''
let speculationCurrent=null,scenarioManualItl='';
function estimateSpeculation(s,r,itl,a=null,x=null){const checks=[['S',s,v=>v>=0&&Number.isInteger(v)],['r',r,v=>v>=0&&v<=1],['ITL_round',itl,v=>v>0],['A',a,v=>v>0&&Number.isInteger(v)],['x',x,v=>v>0]];for(const [name,value,valid] of checks)if(value!=null&&(typeof value!=='number'||!Number.isFinite(value)||!valid(value)))throw Error('请检查 '+name+' 的取值范围。');const neff=s!=null&&r!=null?1+s*r:null,tpot=itl!=null&&neff!=null?itl/neff:null,coefficient=itl!=null&&neff!=null?1000*neff/itl:null,limit=neff!=null&&x!=null?neff*x:null;return {n_eff:neff,tpot_ms:tpot,throughput_tokens_s:coefficient!=null&&a!=null?coefficient*a:null,throughput_per_batch:coefficient,max_round_interval_ms:limit,meets_target:itl!=null&&limit!=null?itl<=limit:null,target_min_throughput:a!=null&&x!=null?1000*a/x:null}}
function scenarioValue(id){const raw=$(id).value.trim();return raw===''?null:Number(raw)}
function scenarioFormat(value,digits=3){return value==null?'未提供':Number(value).toLocaleString('en-US',{maximumFractionDigits:digits})}

function scenarioTexNumber(value){const raw=String(Number(value.toPrecision(12)));if(!/[eE]/.test(raw))return raw;const [a,b]=raw.split(/[eE]/);return a+String.raw`\times 10^{`+Number(b)+'}'}
function scenarioFormulaExpressions(s,r,n){
 const neff=String.raw`N_{\mathrm{eff}}`,round=String.raw`\mathrm{ITL}_{\mathrm{round}}`,factor=n==null?neff:scenarioTexNumber(n);
 const substitution=s==null||r==null||n==null?'':String.raw`=1+`+scenarioTexNumber(s)+String.raw`\times `+scenarioTexNumber(r)+String.raw`=\mathbf{`+factor+'}';
 return [
  {tex:neff+String.raw`=1+S\times r`+substitution,unit:'token / 序列 / 轮'},
  {tex:String.raw`\mathrm{TPOT}=\frac{`+round+'}{'+factor+'}',unit:'ms / token'},
  {tex:String.raw`\mathrm{Throughput}\approx\frac{1000\times A\times `+factor+'}{'+round+'}',unit:'token / s；ITL 单位为 ms'},
  {tex:String.raw`\mathrm{TPOT}\le x\quad\Longleftrightarrow\quad `+round+String.raw`\le `+factor+String.raw`\times x`,unit:'x 的单位为 ms / token'}
 ];
}
function renderSpeculationFormulas(s,r,n){
 const parent=$('scenario-formulas');parent.replaceChildren();
 if(!window.katex){$('scenario-error').textContent='KaTeX 资源未加载，请保留报告目录中的 assets 文件夹。';return}
 for(const expression of scenarioFormulaExpressions(s,r,n)){
  const row=create('div',undefined,'scenario-equation'),math=create('div',undefined,'scenario-equation-math'),unit=create('span',expression.unit,'scenario-equation-unit');
  math.dataset.tex=expression.tex;
  try{katex.render(expression.tex,math,{displayMode:true,throwOnError:true,strict:'error',trust:false,output:'htmlAndMathml'})}
  catch(error){$('scenario-error').textContent='公式渲染失败：'+error.message;parent.replaceChildren();return}
  row.append(math,unit);parent.append(row);
 }
}

function renderSpeculation(){if(!$('scenario-s'))return;const auto=$('scenario-time-source').value==='proxy',ns=overviewCurrent?.cadence.mean,itl=auto?(ns==null?null:ns/1e6):scenarioValue('scenario-itl');$('scenario-itl').readOnly=auto;if(auto)$('scenario-itl').value=itl==null?'':String(Number(itl.toFixed(6)));const s=scenarioValue('scenario-s'),r=scenarioValue('scenario-r'),a=scenarioValue('scenario-a'),x=scenarioValue('scenario-x');$('scenario-error').textContent='';let result;try{result=estimateSpeculation(s,r,itl,a,x)}catch(e){$('scenario-error').textContent=String(e.message);$('scenario-formulas').textContent='参数无效，暂不计算。';$('scenario-results').textContent='';speculationCurrent=null;return}const defaults=D.speculation_defaults;const assumption=s===defaults.s&&r===defaults.r?'S/r 使用页面默认测算假设；'+defaults.s_source+'；'+defaults.r_source:'S/r 使用页面输入的测算假设';const timing=auto?'时间使用当前范围内 '+(overviewCurrent?.cadence.count||0)+' 对相邻 Target forward 启动间隔的均值，属于设备侧代理。':'时间使用手动输入的 ITL_round，来源由输入者确认。';$('scenario-basis').textContent=assumption+'。'+timing+' A 的范围为'+($('scenario-batch-scope').value==='per_dp'?'每 DP 实例':'当前 Batch')+'。';const n=result.n_eff,ntext=scenarioFormat(n),source=auto?'设备侧代理估算':'手动间隔场景估算';renderSpeculationFormulas(s,r,n);const state=result.meets_target==null?(x==null?'输入 x 后计算':itl==null?'需提供 ITL_round 以比较目标':'需提供 S 与 r 以比较目标'):result.meets_target?'在当前假设下满足目标平均 TPOT':'在当前假设下超过目标平均 TPOT';const rows=[['每轮期望有效 token 数 N_eff',n==null?'未测算':ntext+' token/序列/轮','包含额外输出的 1 个 token'],['平均 TPOT 估算',result.tpot_ms==null?'未测算':scenarioFormat(result.tpot_ms)+' ms/token',source],['吞吐量估算',result.throughput_tokens_s==null?(a==null?'A 未提供，数值留空':'需提供有效 S、r 和 ITL_round'):scenarioFormat(result.throughput_tokens_s)+' token/s',result.throughput_per_batch==null?'需提供有效 ITL_round':'固定当前间隔时：'+scenarioFormat(result.throughput_per_batch)+' × A token/s'],['目标允许的最大 ITL_round',result.max_round_interval_ms==null?(n==null?'需提供 S 与 r':'≤ '+ntext+' × x'):scenarioFormat(result.max_round_interval_ms)+' ms',state],['目标 TPOT 对应的最低吞吐量',result.target_min_throughput==null?'需同时提供 A 与 x':scenarioFormat(result.target_min_throughput)+' token/s','相同 Batch 范围、稳态假设']];$('scenario-results').innerHTML=table(['估算项','结果','口径'],rows.map(row=>row.map(esc)));speculationCurrent={measured:false,scenario:{s,r,batch:a,batch_scope:$('scenario-batch-scope').value,target_tpot_ms:x},timing:{source:auto?'target_start_interval_proxy':'manual_round_interval',itl_round_ms:itl,pairs:auto?overviewCurrent?.cadence.count:null},estimate:result,scope:overviewCurrent?.scope}}
function initializeSpeculation(){const defaults=D.speculation_defaults;$('scenario-s').value=defaults.s;$('scenario-r').value=defaults.r;for(const id of ['scenario-s','scenario-r','scenario-a','scenario-x','scenario-batch-scope'])$(id).addEventListener('input',renderSpeculation);$('scenario-itl').addEventListener('input',()=>{if($('scenario-time-source').value==='manual')scenarioManualItl=$('scenario-itl').value;renderSpeculation()});$('scenario-time-source').addEventListener('change',()=>{if($('scenario-time-source').value==='manual')$('scenario-itl').value=scenarioManualItl;renderSpeculation()});renderSpeculation()}
'''
