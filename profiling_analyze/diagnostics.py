"""Evidence-backed candidates, never automatic root-cause or speedup verdicts."""
import hashlib
import json
import math

from .rank_operators import operator_statistics


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def diagnose(report, *, gap_ratio=0.25, rank_ratio=1.5, min_calls=3, limit=20):
    if report.get('schema_version')!=1:raise ValueError('Expected report schema 1')
    if not _number(gap_ratio) or not 0<gap_ratio<1:raise ValueError('gap_ratio must be between 0 and 1')
    if not _number(rank_ratio) or rank_ratio<=1:raise ValueError('rank_ratio must exceed 1')
    if type(min_calls) is not int or min_calls<1:raise ValueError('min_calls must be positive')
    if type(limit) is not int or not 1<=limit<=100:raise ValueError('limit must be between 1 and 100')
    findings=[];unavailable=[]

    def candidate(rule,scope,title,observation,evidence,hypotheses,missing,next_check):
        ident=hashlib.sha256(json.dumps([rule,scope,observation],sort_keys=True,ensure_ascii=True).encode()).hexdigest()[:20]
        findings.append(dict(id='candidate:'+ident,rule_id=rule,status='candidate_not_root_cause',
            scope=scope,title=title,observation=observation,evidence=evidence,
            alternative_explanations=hypotheses,missing_evidence=missing,next_validation=next_check))

    for view in report.get('views',[]):
        if view.get('selection')!='overview' or view.get('scope')!='model':continue
        metrics=view.get('metrics',{});span=metrics.get('duration_ns',{});gap=metrics.get('gap_ns',{})
        if not _number(span.get('value')) or span['value']<=0 or not _number(gap.get('value')):
            unavailable.append(dict(rule_id='member_gap',reason='missing_observed_span_or_gap'))
            continue
        ratio=gap['value']/span['value']
        if ratio>=gap_ratio:
            candidate('member_gap',dict(selection='overview',scope='model',
                rank_id=report.get('rank_overview',{}).get('reference_rank',report.get('metadata',{}).get('rank_id'))),
                '已归属设备成员之间存在较大未覆盖间隔',
                dict(span_ns=span['value'],gap_ns=gap['value'],gap_ratio=ratio,threshold=gap_ratio,
                     formula='reported mean member gap / reported mean member span',metric_status=gap.get('status')),
                dict(report_field='views[selection=overview,scope=model].metrics',
                     references=[span.get('evidence'),gap.get('evidence')],
                     step_ids_sample=view.get('step_ids',[])[:8],step_count=len(view.get('step_ids',[]))),
                ['Host 提交迟','设备依赖或通信等待','当前成员之外的设备工作或采集缺口'],
                ['完整设备活动覆盖','关联 Host 提交与同步事件','跨侧时间比较的时钟依据'],
                '定位同一间隙前后的设备事件和 Host 提交；区分晚提交与已提交后等待。')

    data=report.get('rank_operators');overview=report.get('rank_overview')
    if not data or not overview:
        unavailable.append(dict(rule_id='rank_variant',reason='cross_rank_operator_evidence_unavailable'))
    else:
        block=data.get('statistics',{}).get('model')
        if block is None and 'samples' in data:
            block=operator_statistics(data,overview,'model')
        if block is None:
            block=dict(rank_ids=[],operators=[])
        if len(block['rank_ids'])<2:
            unavailable.append(dict(rule_id='rank_variant',reason='fewer_than_two_complete_ranks'))
        else:
            for op in block['operators']:
                scope=dict(scope='model',selection='overview',variant_id=op.get('variant_id'),operator_name=op['name'])
                if not op.get('variant_id') or not all(op.get(k) for k in ('input_shapes','input_dtypes','input_formats')):
                    unavailable.append(dict(rule_id='rank_variant',variant_id=op.get('variant_id'),reason='signature_incomplete_or_legacy_name_aggregate'))
                    continue
                values=op['rank_values'];counts={rank:v['count'] for rank,v in values.items()}
                maximum,minimum=max(counts.values()),min(counts.values())
                evidence=dict(report_field='rank_operators.samples',variant_id=op['variant_id'],
                    rank_values=values,common_step_count=block['step_count'],excluded_ranks=block['excluded_ranks'])
                if maximum>=min_calls and (minimum==0 or maximum/minimum>=rank_ratio):
                    candidate('variant_call_skew',scope,'同一算子变体在各 Rank 的调用量不同',
                        dict(counts=counts,max_count=maximum,min_count=minimum,threshold_ratio=rank_ratio),evidence,
                        ['请求或专家路由负载不同','合法的并行角色差异','相同算子名下其他变体分布不同'],
                        ['各 Rank 的实际请求或专家 token 分配','同质并行角色确认'],
                        '先核对每 Rank 的 token/专家负载与角色，再判断是否需要调整负载分配。')
                elif minimum>=min_calls and maximum==minimum:
                    per_call={rank:v['duration_ns']/v['count'] for rank,v in values.items()}
                    low,high=min(per_call.values()),max(per_call.values())
                    if low>0 and high/low>=rank_ratio:
                        candidate('variant_duration_skew',scope,'同一变体且调用次数相同时，平均单次耗时存在差异',
                            dict(mean_per_call_ns=per_call,ratio=high/low,threshold_ratio=rank_ratio,call_count=minimum),evidence,
                            ['流并发或资源争用不同','缓存或频率状态不同','运行路径或算子实现不同'],
                            ['逐次耗时分布','并发与硬件遥测','实际执行路径'],
                            '在相同 Shape、并发和频率条件下复测，并检查慢调用对应的 PMU 与时间线。')
    return dict(schema_version='profiling-analyze-candidates/1',rules_version=1,
        thresholds=dict(gap_ratio=gap_ratio,rank_ratio=rank_ratio,min_calls=min_calls,
                        meaning='configurable investigation triggers, not universal hardware limits'),
        candidate_count=len(findings),candidates=findings[:limit],truncated=len(findings)>limit,
        unavailable_rule_count=len(unavailable),unavailable_rules=unavailable[:limit],
        unavailable_rules_truncated=len(unavailable)>limit,
        limitations=['Candidates need further evidence; no root cause or attainable speedup is asserted',
                    'Single-rank member gaps do not establish whole-device idle or Host slowness'])
