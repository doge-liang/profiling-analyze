"""Analytical matrix-work estimates from audited execution signatures.

No counter is required. Published precision peaks, inferred execution shapes,
and optional model scenarios remain distinct from measured device durations.
"""
import csv
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .resource_estimates import DENSE, QUANT, BATCH, GROUPED
from .runtime_evidence import script_parameters
from .supplementary import file_info

SCHEMA = 'matrix-mfu-estimates/1'
CONTRACT = Path(__file__).resolve().parents[1]/'configs/mfu-dspark-source-contract.json'
DTYPES = {'DT_BF16':'bf16','BFLOAT16':'bf16','DT_FLOAT16':'fp16','FLOAT16':'fp16',
          'DT_FLOAT8_E4M3FN':'fp8','DT_FLOAT8_E5M2':'fp8','FLOAT8_E4M3FN':'fp8',
          'FLOAT':'fp32','FLOAT32':'fp32','DT_FLOAT':'fp32',
          'DT_FLOAT4_E2M1':'fp4','DT_FLOAT4_E1M2':'fp4'}
MATRICES = {DENSE, QUANT, BATCH, GROUPED}
REASONS = {
    'not_matrix_scope':'本项只估算矩阵主体；该算子不在矩阵范围',
    'invalid_signature':'矩阵维度或 ND 布局未通过检查',
    'precision_peak_unknown':'FLOPs 可计算，但当前计算精度的 Cube 峰值未确定',
    'fp32_mode_unknown':'FP32 存储 dtype 不能确定是否采用 TF32；不套用 Vector FP32 峰值',
    'group_rows_unknown':'group_list 有效行数未记录，缓冲区 Shape 只给容量',
    'group_scenario_unavailable':'分组矩阵的模型/路由场景或签名条件不满足',
}


def parts(value):
    return str(value or '').strip().strip('"').split(';')


def shapes(value):
    result=[]
    for part in parts(value):
        if not part.strip():result.append(None);continue
        dims=tuple(int(n.strip()) for n in part.split(','))
        if any(n<=0 for n in dims):raise ValueError('Nonpositive shape')
        result.append(dims)
    return result


def reviewed_context(conditions, runtime_root=None, runtime_script=None):
    """Enable a narrowly reviewed MoE scenario, never an observed routing count."""
    result=dict(enabled=False,rule='dspark_force_eplb_full_batch_v1',sources=[],assumptions=[])
    if not runtime_root and not runtime_script:return result
    if not runtime_root or not runtime_script:
        raise ValueError('MFU source scenario requires both runtime root and actual script')
    rules=json.loads(CONTRACT.read_text(encoding='utf-8'))
    root=Path(runtime_root).resolve()
    for relative,digest in rules['files'].items():
        if not (root/relative).is_file():
            result['reason']='scenario_source_missing:'+relative;return result
        source=file_info(root/relative)
        result['sources'].append(source)
        if source['sha256']!=digest:
            result['reason']='scenario_source_changed:'+relative;return result
    flags=script_parameters(runtime_script)
    result['sources'].append(file_info(runtime_script))
    if flags.get('--additional-config',{}).get('enable_force_eplb') is not True:
        result['reason']='force_eplb_not_enabled';return result
    deployment=conditions.get('deployment',{});target=conditions.get('models',{}).get('target',{})
    speculation=conditions.get('speculation',{});work=conditions.get('workload',{})
    dp,ep,topk=deployment.get('dp'),deployment.get('ep'),target.get('num_experts_per_tok')
    batch=work.get('batch_size');tokens=speculation.get('num_speculative_tokens')
    experts=target.get('n_routed_experts')
    if not (target.get('model_type')=='deepseek_v4' and speculation.get('method')=='dspark'
            and speculation.get('enabled') is True and work.get('batch_scope')=='per_dp'
            and deployment.get('tp')==deployment.get('pp')==1
            and all(type(x) is int and x>0 for x in (dp,ep,topk,batch,tokens,experts))
            and dp==ep==topk and experts%ep==0):
        result['reason']='model_or_parallel_scenario_not_supported';return result
    result.update(enabled=True,dp=dp,ep=ep,topk=topk,batch=batch,experts=experts,
        query_tokens_per_request={'target':tokens+1,'draft':tokens},a8w4_reference_compute_dtype='fp8',
        assumptions=[
            '沿用已确认的每 DP Batch 测算值；假设各 DP 在被选周期均为该满 Batch',
            'force-EPLB 源码 topK=EP 的轮转分配使每个有效 token 向每个 EP Rank 分配一次',
            '专家按连续块部署、无冗余专家或动态重排；权重组数必须与专家数/EP一致',
            '两端场景分别采用 B×q 个有效位置与全部图执行位置；不是实测 mask 或置信区间',
            'A8W4 参考实现把 W4 展开为 xType 后进入 Cube，使用官方 FP8 Cube 峰值；未认证部署二进制选路',
        ])
    return result


def estimate(name, signature, hardware, *, context=None, role=None, execution_tokens=None):
    out=dict(status='unavailable',matrix=name in MATRICES,formula=None,parameters={},
        flops_low=None,flops_high=None,normalized_ns_low=None,normalized_ns_high=None,
        compute_dtype=None,peak_tflops=None,reason='not_matrix_scope',basis='none')
    if name not in MATRICES:return out
    out['reason']='invalid_signature'
    try:
        ins=shapes(signature[0]);types=parts(signature[1]);formats=parts(signature[2]);outs=shapes(signature[3])
        if len(ins)<2 or not ins[0] or not ins[1] or not outs or not outs[0] or len(types)<2 or len(formats)<2:return out
        a,b,y=ins[0],ins[1],outs[0]
        if formats[0]!='ND':return out
        if name==GROUPED:
            out['reason']='group_rows_unknown'
            if len(a)!=2 or len(y)!=2 or a[0]!=y[0] or formats[1]!='FRACTAL_NZ':return out
            capacity,k=a;n=y[1]
            if len(b)!=5 or math.prod(b[1:])!=k*n:return out
            out.update(formula='2 * sum(M_g) * N * K',parameters=dict(capacity_rows=capacity,k=k,n=n,groups=b[0]),
                       capacity_flops_upper=2*capacity*n*k)
            c=context or {}
            if not c.get('enabled'):return out
            out['reason']='group_scenario_unavailable'
            if (role not in ('target','draft') or type(execution_tokens) is not int or execution_tokens<=0
                or b[0]!=c['experts']//c['ep'] or [DTYPES.get(t) for t in types[:2]]!=['fp8','fp4']):return out
            effective=c['batch']*c['query_tokens_per_request'][role]
            if effective>execution_tokens or execution_tokens%c['query_tokens_per_request'][role]:return out
            low,high=c['dp']*effective,c['dp']*execution_tokens
            if high>capacity:return out
            out.update(flops_low=2*low*n*k,flops_high=2*high*n*k,compute_dtype='fp8',basis='model_scenario',
                formula='2 * (DP * token_positions_per_DP) * N * K',
                parameters=dict(m_low=low,m_high=high,k=k,n=n,capacity_rows=capacity,groups=b[0],
                    effective_positions_assumption=effective,execution_positions=execution_tokens),
                precision_basis='A8W4 reference source expands weights to FP8 for Cube; scenario estimate')
        else:
            if formats[1]!='ND':return out
            if name==BATCH:
                if len(a)!=3 or len(b)!=3 or len(y)!=3:return out
                m,batch,k=a
                if b[:2]!=(batch,k) or y!=(m,batch,b[2]):return out
                n=b[2];flops=2*batch*m*n*k
                out.update(formula='2 * B * M * N * K',parameters=dict(batch=batch,m=m,n=n,k=k))
            else:
                if len(a)!=2 or len(b)!=2 or len(y)!=2:return out
                m,n=y
                ks={left[1] for left in (a,a[::-1]) for right in (b,b[::-1]) if left[0]==m and right[1]==n and left[1]==right[0]}
                if len(ks)!=1:return out
                k=ks.pop();flops=2*m*n*k
                out.update(formula='2 * M * N * K',parameters=dict(m=m,n=n,k=k))
            out.update(flops_low=flops,flops_high=flops,basis='execution_shape')
            dtype=[DTYPES.get(t) for t in types[:2]]
            if dtype[0] is None or dtype[0]!=dtype[1]:
                out.update(reason='precision_peak_unknown',status='flops_only');return out
            out['compute_dtype']=dtype[0]
            if dtype[0]=='fp32':
                out.update(reason='fp32_mode_unknown',status='flops_only');return out
            if name in (QUANT,BATCH) and dtype[0]!='fp8':
                out.update(reason='precision_peak_unknown',status='flops_only');return out
        precision=out['compute_dtype']
        peak=hardware.get({'fp4':'mxfp4_tflops'}.get(precision,precision+'_tflops'))
        if hardware.get('compute_scope')!='cube' or type(peak) not in (int,float) or not math.isfinite(peak) or peak<=0:
            out.update(reason='precision_peak_unknown',status='flops_only');return out
        out.update(peak_tflops=peak,normalized_ns_low=out['flops_low']/(peak*1000),
            normalized_ns_high=out['flops_high']/(peak*1000),reason=None,status='estimated')
    except (ValueError,TypeError,IndexError,OverflowError):
        return dict(out,status='unavailable',flops_low=None,flops_high=None,reason='invalid_signature')
    return out


FIELDS=('flops_low','flops_high','normalized_ns_low','normalized_ns_high',
        'kernel_count','kernel_time_ns','matrix_count','matrix_time_ns','covered_count','covered_time_ns',
        'shape_count','scenario_count','flops_only_count','known_flops_low','known_flops_high')


def empty():return {k:0 for k in FIELDS}


def add_row(total, row, value):
    count,duration=row[1],row[2]
    total['kernel_count']+=count;total['kernel_time_ns']+=duration
    if value['matrix']:
        total['matrix_count']+=count;total['matrix_time_ns']+=duration
    if value['flops_low'] is not None:
        total['known_flops_low']+=value['flops_low']*count
        total['known_flops_high']+=value['flops_high']*count
    if value['normalized_ns_low'] is not None:
        for key in FIELDS[:4]:total[key]+=value[key]*count
        total['covered_count']+=count;total['covered_time_ns']+=duration
        total['shape_count' if value['basis']=='execution_shape' else 'scenario_count']+=count
    elif value['flops_low'] is not None:
        total['flops_only_count']+=count


def finish(total, duration):
    out=dict(total,duration_ns=duration)
    for suffix in ('low','high'):
        out['ratio_'+suffix]=out['normalized_ns_'+suffix]/duration if duration>0 and total['covered_count'] else None
    out['kernel_time_coverage']=total['covered_time_ns']/total['kernel_time_ns'] if total['kernel_time_ns'] else None
    out['matrix_time_coverage']=total['covered_time_ns']/total['matrix_time_ns'] if total['matrix_time_ns'] else None
    out['scope']='matrix subset of assigned model kernels; denominator is the selected device observation window'
    return out


def augment_payload(payload, conditions, context=None):
    for call in payload['calls']:
        for row in call['operators']:
            if len(row)!=9 and not (payload.get('mfu_schema')==SCHEMA and len(row)==10 and isinstance(row[9],str)):
                raise ValueError('Unsupported operator row extension; original fields must not be dropped')
    hardware=conditions.get('hardware',{}).get('performance') or {}
    tokens={}
    for row in payload.get('inputs',[]):
        try:
            shape=shapes(row['shape'])[0]
            if shape:tokens[row['cycle_id'],row['role']]=math.prod(shape)
        except (ValueError,TypeError):pass
    variants=payload['variants']
    for variant in variants:
        variant['mfu_estimates']={'shape':estimate(variant['name'],variant['signature'],hardware)}
    whole={}
    for call in payload['calls']:
        total=empty()
        for row in call['operators']:
            variant=variants[row[0]];key='shape'
            if variant['name']==GROUPED and (context or {}).get('enabled'):
                t=tokens.get((call['cycle_id'],call['role']))
                key=call['role']+':'+str(t)
                if key not in variant['mfu_estimates']:
                    variant['mfu_estimates'][key]=estimate(variant['name'],variant['signature'],hardware,
                        context=context,role=call['role'],execution_tokens=t)
            del row[9:];row.append(key)
            add_row(total,row,variant['mfu_estimates'][key])
        call['resources']['mfu']=finish(total,call['resources']['duration_ns'])
        if call['group']=='whole':
            pair=(call['cycle_id'],call['role'])
            if pair in whole:raise ValueError('Duplicate model whole scope would double-count FLOPs')
            whole[pair]=total
    for period in payload['periods']:
        total=empty()
        for role in ('target','draft'):
            for key,value in whole.get((period['cycle_id'],role),{}).items():total[key]+=value
        period['resources']['mfu']=finish(total,period['duration_ns'])
    payload['mfu_schema']=SCHEMA
    return payload


def measurement_digest(payload):
    """Ignore only new estimate fields; all original data must remain identical."""
    p=deepcopy(payload);p.pop('mfu_schema',None)
    for v in p['variants']:v.pop('mfu_estimates',None)
    for entry in [*p['calls'],*p['periods']]:
        entry['resources'].pop('mfu',None)
        for row in entry.get('operators',[]):del row[9:]
    return hashlib.sha256(json.dumps(p,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def augment_report(directory, runtime_root=None, runtime_script=None):
    from .device_template_data import encode
    folder=Path(directory).resolve();overview_path=folder/'data/overview.js'
    text=overview_path.read_text(encoding='utf-8');prefix='window.REPORT_DATA='
    if not text.startswith(prefix) or not text.endswith(';'):raise ValueError('Expected device-template overview')
    overview=json.loads(text[len(prefix):-1]);conditions=overview['conditions']
    from .mfu_html import upgrade_script, upgrade_page, install
    upgrade_script((folder/'assets/report.js').read_text(encoding='utf-8'))
    upgrade_page((folder/'workload_report.html').read_text(encoding='utf-8'))
    context=reviewed_context(conditions,runtime_root,runtime_script)
    records={(r['rank_id'],r['cycle_id']):r for r in overview['records']}
    validation=[];rank_summaries=[];details=[]
    for rank in overview['ranks']:
        rid=rank['rank_id'];path=folder/f'data/rank-{rid}.js'
        raw=path.read_text(encoding='utf-8');head='window.registerReportRank('+json.dumps(rid)+','
        if not raw.startswith(head) or not raw.endswith(');'):raise ValueError('Invalid Rank payload wrapper')
        source=file_info(path);payload=json.loads(raw[len(head):-2]);before=measurement_digest(payload)
        augment_payload(payload,conditions,context)
        if measurement_digest(payload)!=before:raise ValueError('MFU update changed original measurements or membership')
        total=empty();duration=0;selected=0
        for period in payload['periods']:
            rec=records[rid,period['cycle_id']]
            rec['mfu']=period['resources']['mfu']
            if rec['metrics'].get('target_forward') is None or rec['metrics'].get('draft_forward') is None:continue
            selected+=1;duration+=period['duration_ns']
            for key in FIELDS:total[key]+=rec['mfu'][key]
        rank_summaries.append(dict(rank=rid,periods=selected,**finish(total,duration)))
        for vid,variant in enumerate(payload['variants']):
            for key,value in variant['mfu_estimates'].items():
                if not value['matrix']:continue
                details.append(dict(rank=rid,variant_id=vid,context=key,name=variant['name'],signature=variant['signature'],**value))
        if file_info(path)!=source:raise ValueError('Rank payload changed during estimation')
        path.write_text(head+encode(payload)+');',encoding='utf-8')
        validation.append(dict(rank=rid,source=source,measurement_sha256=before,measurements_unchanged=True))
        print('Estimated MFU for Rank '+rid,flush=True)
    for source in context['sources']:
        if file_info(source['path'])!=source:raise ValueError('MFU runtime source changed during estimation')
    overview['mfu_context']=context
    overview['mfu_source']='mfu_estimates.json'
    overview['missing']['mfu']='矩阵部分按 Shape/配置估算；Attention 有效 KV 长度、非矩阵算子及未确定精度仍单列'
    overview_path.write_text(prefix+encode(overview)+';',encoding='utf-8')
    total=empty();duration=0
    for rank in rank_summaries:
        duration+=rank['duration_ns']
        for key in FIELDS:total[key]+=rank[key]
    result=dict(schema_version=SCHEMA,formula='sum(F_i / P_i) / T; FMA=2 FLOPs; P_i is per-NPU Cube precision peak',
        scope='assigned matrix subset; execution tensor sizes include graph padding; model scenarios are conditional, not measured masks',
        cross_rank_policy='sum of Rank-local normalized times / sum of selected Rank-local durations; no aligned cluster step inferred',
        ranks=rank_summaries,overall=finish(total,duration),context=context,variants=details,
        limitations=['Attention and non-matrix arithmetic excluded','Unknown FP32/TF32 compute mode has FLOPs only',
                    'MoE interval represents two full-Batch/mask scenarios, not a confidence interval',
                    'Published nominal peaks; no frequency scaling or measured utilization claimed'])
    (folder/'mfu_estimates.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'mfu_validation.json').write_text(json.dumps(dict(schema_version=SCHEMA,checks=validation,
        rule_source=file_info(Path(__file__)),measurements_unchanged=True),ensure_ascii=False,indent=2),encoding='utf-8')
    install(folder)
    return result
