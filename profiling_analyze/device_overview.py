"""Scope-consistent distributions for independent rank-local device periods."""
import bisect
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from .phase_analysis import merge, ACTIVE_TASKS
from .supplementary import file_info
from .device_mean_trace import trace_record,summarize_trace,DEFINITIONS as TRACE_DEFINITIONS

SCHEMA='device-overview/3'
GROUPS={
    'target':('target_forward','target_graph_aux','target_logits'),
    'draft':('draft_forward','draft_auxiliary','draft_logits','draft_markov','draft_feature_fusion','draft_context_kv'),
    'sampling':('sampling_verify','sampling_output'),'input':('input_prepare',),
    'other':('other_activity_in_window',),
}
METRICS=[
    dict(key='target',name='Target 模型执行',basis='forward、图内辅助任务与 logits；执行区间去重'),
    dict(key='draft',name='Draft 模型执行',basis='Target 特征融合、context KV 预计算、forward、辅助 Stream、logits 与 Markov Head；执行区间去重'),
    dict(key='sampling',name='Sampling / Verify',basis='Target 与 Draft 的采样、投机校验、结果处理及输出复制；执行区间去重，覆盖情况见任务归属校验'),
    dict(key='input',name='Input Prepare',basis='Target/Draft 输入复制、索引、位置、slot mapping 与 Attention 元数据准备；执行区间去重'),
    dict(key='other',name='其他已观测活动',basis='区间内未关联任务、其他周期任务及未分类阶段；可与模型活动重叠'),
    dict(key='free',name='Free（周期内）',basis='本周期观察区间减去本卡所有导出活动任务的执行区间'),
    dict(key='duration',name='设备侧执行耗时',basis='已关联任务最晚结束减去最早开始，包含区间内空闲'),
    dict(key='active',name='设备活动时间',basis='本周期观察区间内所有导出活动任务的执行区间并集'),
    dict(key='target_forward',name='Target forward',basis='主执行 Stream 的 forward 起止时间'),
    dict(key='draft_forward',name='Draft forward',basis='主执行 Stream 的 forward 起止时间'),
    dict(key='draft_feature_fusion',name='Draft：Target 特征融合',basis='Target 多层 hidden states 拼接、投影与归一化；设备活动时间'),
    dict(key='draft_context_kv',name='Draft：Context KV 预计算',basis='Draft 各层上下文 KV 投影、归一化、RoPE 与缓存写入；设备活动时间'),
    dict(key='overlap',name='阶段并发时间',basis='至少两个活动阶段同时执行的区间长度，三阶段重叠也只计一次'),
]


def length(intervals):
    return sum(b-a for a,b in merge(intervals))


def overlap_time(groups):
    changes=defaultdict(int)
    for spans in groups:
        for a,b in merge(spans):changes[a]+=1;changes[b]-=1
    previous=None;count=0;result=0
    for point,delta in sorted(changes.items()):
        if previous is not None and count>=2:result+=point-previous
        count+=delta;previous=point
    return result


def period_record(rank,cycle):
    phases=cycle['phases'];span=cycle['span_ns']
    intervals={key:merge(tuple(i) for p in phases if p['stage'] in stages for i in p['intervals']) for key,stages in GROUPS.items()}
    known={stage for stages in GROUPS.values() for stage in stages}|{'free'}
    extra=[i for p in phases if p['stage'] not in known for i in p['intervals']]
    intervals['other']=merge([*intervals['other'],*extra])
    for spans in intervals.values():
        if any(a<0 or b>span or b<a for a,b in spans):raise ValueError('Stage interval outside period observation range')
    metric={key:length(spans) if spans or key=='other' else None for key,spans in intervals.items()}
    metric.update(free=cycle['free_ns'],duration=span,active=cycle['active_window_ns'],
                  target_forward=cycle.get('target',{}).get('span_ns') if cycle.get('target') else None,
                  draft_forward=cycle.get('draft',{}).get('span_ns') if cycle.get('draft') else None,
                  overlap=overlap_time(intervals.values()))
    for key in ('draft_feature_fusion','draft_context_kv'):
        spans=[tuple(i) for p in phases if p['stage']==key for i in p['intervals']]
        metric[key]=length(spans) if spans else None
    observed_union=length(i for spans in intervals.values() for i in spans)
    if observed_union!=cycle['active_window_ns']:
        raise ValueError('Grouped NPU stages do not cover observed activity')
    if metric['free'] is not None and observed_union+metric['free']!=span:
        raise ValueError('Activity/Free observation range mismatch')
    return dict(rank_id=rank,cycle_id=cycle['cycle_id'],ordinal=cycle['ordinal'],first=cycle['first'],
        start_ns=cycle['start_ns'],end_ns=cycle['end_ns'],target_start_ns=str(cycle['target']['start_ns']) if cycle.get('target') else None,
        metrics=metric,known_active_ns=cycle['owned_active_ns'],active_prefix_start_ns=None,active_prefix_end_ns=None,
        free_verified=cycle['free_ns'] is not None,mean_trace=trace_record(cycle))


class ActivityPrefix:
    def __init__(self,intervals):
        self.spans=merge(intervals);self.ends=[b for a,b in self.spans];self.prefix=[0]
        for a,b in self.spans:self.prefix.append(self.prefix[-1]+b-a)
    def at(self,t):
        i=bisect.bisect_right(self.ends,t)
        value=self.prefix[i]
        if i<len(self.spans):value+=max(0,min(t,self.spans[i][1])-self.spans[i][0])
        return value


def build_records(report,directory=None):
    records=[];sources=[]
    for rank in report['ranks']:
        cycles=rank['stats']['cycles']
        fingerprint=hashlib.sha256(json.dumps([{k:c.get(k) for k in ('cycle_id','ordinal','first','start_ns','end_ns','span_ns','active_window_ns','free_ns','target','draft','owned_active_ns','phases')} for c in cycles],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        folder=Path(directory)/'ranks'/rank['rank_id'] if directory else None
        source=dict(file_info(folder/'device_events.csv'),path='ranks/'+rank['rank_id']+'/device_events.csv') if folder and (folder/'device_events.csv').exists() else None
        cache=folder/'overview_records.json' if folder else None
        if cache and cache.exists():
            saved=json.loads(cache.read_text(encoding='utf-8'))
            if saved.get('schema_version')==SCHEMA and saved.get('statistics_sha256')==fingerprint and saved.get('source')==source:
                records.extend(saved['records'])
                if source:sources.append(source)
                continue
        rows=[period_record(rank['rank_id'],c) for c in cycles]
        if source:
            intervals=[]
            with (folder/'device_events.csv').open(encoding='utf-8-sig',newline='') as f:
                for task in csv.DictReader(f):
                    if task['task_type'] in ACTIVE_TASKS:intervals.append((int(task['start_ns']),int(task['end_ns'])))
            prefix=ActivityPrefix(intervals)
            for row in rows:
                row['active_prefix_start_ns']=prefix.at(int(row['start_ns']))
                row['active_prefix_end_ns']=prefix.at(int(row['end_ns']))
            after=dict(file_info(folder/'device_events.csv'),path=source['path'])
            if source!=after:raise ValueError('Task CSV changed during overview statistics')
            sources.append(source)
        if cache:
            cache.write_text(json.dumps(dict(schema_version=SCHEMA,statistics_sha256=fingerprint,source=source,records=rows),ensure_ascii=False,indent=2),encoding='utf-8')
        records.extend(rows)
    return dict(schema_version=SCHEMA,metric_definitions=METRICS,trace_definitions=TRACE_DEFINITIONS,records=records,sources=sources,
        policy='Independent Rank-period samples; no cross-Rank iteration alignment. Phase unions are computed before aggregation.')


def quantile(values,q):
    if not values:return None
    ordered=sorted(values);pos=(len(ordered)-1)*q;i=math.floor(pos);f=pos-i
    return ordered[i]+f*(ordered[min(i+1,len(ordered)-1)]-ordered[i])


def distribution(samples):
    valid=[s for s in samples if s['value'] is not None and math.isfinite(s['value'])]
    if not valid:return dict(count=0,rank_count=0,mean=None,p50=None,p95=None,min=None,max=None,stddev=None,cv_percent=None,max_sample=None,rank_means=[])
    values=[s['value'] for s in valid];mean=sum(values)/len(values);std=math.sqrt(sum((x-mean)**2 for x in values)/len(values))
    groups=defaultdict(list)
    for s in valid:groups[s['rank_id']].append(s['value'])
    rank_means=[dict(rank_id=rid,count=len(xs),mean=sum(xs)/len(xs)) for rid,xs in sorted(groups.items(),key=lambda x:int(x[0]))]
    extreme=max(valid,key=lambda x:x['value'])
    return dict(count=len(values),rank_count=len(groups),mean=mean,p50=quantile(values,.5),p95=quantile(values,.95),
        min=min(values),max=max(values),stddev=std,cv_percent=100*std/mean if mean>0 else None,
        max_sample={k:extreme[k] for k in ('rank_id','cycle_id','value')},rank_means=rank_means)


def summarize_range(records,rank_ids,start=0,end=None,exclude_first=True):
    ids=set(map(str,rank_ids))
    selected=[r for r in records if r['rank_id'] in ids and r['ordinal']>=start and (end is None or r['ordinal']<=end) and not (exclude_first and r['first'])]
    groups=defaultdict(list)
    for r in selected:groups[r['rank_id']].append(r)
    metrics={}
    for definition in METRICS:
        key=definition['key'];samples=[dict(rank_id=r['rank_id'],cycle_id=r['cycle_id'],value=r['metrics'].get(key)) for r in selected]
        stats=distribution(samples)
        total_window=sum(r['metrics']['duration'] for r in selected)
        stats['time_share_percent']=(100*sum(s['value'] for s in samples)/total_window if total_window>0 and stats['count']==len(selected) else None)
        metrics[key]=stats
    cadence=[];continuous=[]
    for rid,rs in sorted(groups.items(),key=lambda x:int(x[0])):
        rs.sort(key=lambda r:r['ordinal'])
        for a,b in zip(rs,rs[1:]):
            if b['ordinal']==a['ordinal']+1 and a['target_start_ns'] is not None and b['target_start_ns'] is not None:
                duration=int(b['target_start_ns'])-int(a['target_start_ns'])
                if duration>=0:cadence.append(dict(rank_id=rid,cycle_id=a['cycle_id'],value=duration))
        first=min(rs,key=lambda r:int(r['start_ns']));last=max(rs,key=lambda r:int(r['end_ns']))
        span=int(last['end_ns'])-int(first['start_ns'])
        activity=(last['active_prefix_end_ns']-first['active_prefix_start_ns'] if all(r['free_verified'] for r in rs)
                  and last['active_prefix_end_ns'] is not None and first['active_prefix_start_ns'] is not None else None)
        continuous.append(dict(rank_id=rid,count=len(rs),start_ns=first['start_ns'],end_ns=last['end_ns'],span_ns=span,
                               active_ns=activity,free_ns=span-activity if activity is not None else None))
    valid_cont=[r for r in continuous if r['free_ns'] is not None]
    denominator=sum(r['span_ns'] for r in valid_cont)
    return dict(scope=dict(rank_ids=sorted(ids,key=int),start=start,end=end,exclude_first=exclude_first),
        sample_count=len(selected),rank_count=len(groups),metrics=metrics,cadence=distribution(cadence),continuous=continuous,
        continuous_free_percent=100*sum(r['free_ns'] for r in valid_cont)/denominator if denominator else None,
        continuous_rank_count=len(valid_cont),known_activity_percent=(100*sum(r['known_active_ns'] for r in selected)/sum(r['metrics']['active'] for r in selected) if sum(r['metrics']['active'] for r in selected)>0 else None),
        quantile_method='Linear interpolation at (N-1)*q',dispersion='Population standard deviation; CV=stddev/mean')


def export_overview(data,directory):
    directory=Path(directory)
    ranks=sorted({r['rank_id'] for r in data['records']},key=int)
    end=max((r['ordinal'] for r in data['records']),default=0)
    summary=summarize_range(data['records'],ranks,0,end,True)
    trace=summarize_trace([r for r in data['records'] if not r['first']])
    (directory/'overview_trace_default.json').write_text(json.dumps(dict(schema_version='device-mean-trace/1',definitions=TRACE_DEFINITIONS,**trace),ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/'overview_records.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    (directory/'overview_default.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (directory/'overview_default.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['metric','count','rank_count','mean','p50','p95','min','max','stddev','cv_percent','time_share_percent'])
        w.writeheader()
        for key,stats in summary['metrics'].items():w.writerow(dict(metric=key,**{k:stats.get(k) for k in w.fieldnames if k!='metric'}))
    return summary
