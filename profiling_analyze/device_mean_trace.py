"""Mean-period schematic that preserves activity masks and verified Free totals."""
from collections import defaultdict
import bisect
from .phase_analysis import merge,subtract

REGIONS=['Target forward 前','Target forward 范围内','Target forward 后至 Draft forward 前','Draft forward 范围内','Draft forward 后']
GAPS=['Target 前','Target 模型内部','Target 后至 Draft 前','Draft 模型内部','Draft 后 / 收尾']
ROWS=[dict(key=k,name=n,color=c) for k,n,c in (
    ('target','Target 模型执行','#2563eb'),('draft','Draft 模型执行','#10a37f'),
    ('sampling','Sampling / Verify','#e45c78'),('input','Input Prepare','#8b5cf6'),
    ('free','Free（周期内）','#ccd6e2'),('other','其他已观测活动','#94a3b8'))]
CHILDREN=[]
for parent,entries in (
    ('target',[('target_forward','Target forward'),('target_graph_aux','图内辅助任务'),('target_logits','Target logits')]),
    ('draft',[('draft_feature_fusion','Target 特征融合'),('draft_context_kv','Context KV 预计算'),('draft_forward','Draft forward'),
              ('draft_auxiliary','辅助 Stream'),('draft_logits','Draft logits'),('draft_markov','Markov Head')]),
    ('sampling',[(s+':'+r,('Target ' if r=='target' else 'Draft ' if r=='draft' else '')+label)
                 for r in ('target','draft','all') for s,label in (('sampling_verify','采样 / 投机校验'),('sampling_output','结果复制'))]),
    ('input',[('input_prepare:'+r,('Target ' if r=='target' else 'Draft ' if r=='draft' else '')+'输入与元数据准备') for r in ('target','draft','all')]),
    ('other',[('other_activity_in_window','其他已观测活动')])):
    for key,name in entries:CHILDREN.append(dict(key=key,name=name,parent=parent,bit=1<<len(CHILDREN)))
DEFINITIONS=dict(rows=ROWS,children=CHILDREN,regions=REGIONS,gap_positions=GAPS,
    policy='逐周期按 forward 边界分区，再按并发活动组合合并零散片段；以平均相对位置排列。保留阶段并集、并发与 Free 总量；色块不表示一次连续执行。')


def trace_record(cycle):
    span=cycle['span_ns'];origin=int(cycle['start_ns'])
    def unavailable(reason):return dict(available=False,reason=reason)
    if cycle.get('free_ns') is None:return unavailable('Free 尚未完成设备任务覆盖核验')
    bounds=[]
    for role in ('target','draft'):
        p=cycle.get(role)
        if not p or p.get('start_ns') is None:return unavailable('缺少模型 forward 边界')
        a=int(p['start_ns'])-origin
        b=int(p['end_ns'])-origin if p.get('end_ns') is not None else a+p.get('span_ns',0)
        bounds.extend((a,b))
    edges=[0,*bounds,span]
    if span<=0 or edges!=sorted(edges) or bounds[0]==bounds[1] or bounds[2]==bounds[3]:
        return unavailable('forward 顺序或观察窗口不支持当前统计示意布局；请查看真实周期 Tracing')
    indices={d['key']:i for i,d in enumerate(CHILDREN)};changes=defaultdict(list);active=[];free=[];envelopes=defaultdict(list)
    for x in edges:changes[x]
    for p in cycle['phases']:
        if p['stage']=='free':free.extend(tuple(i) for i in p['intervals']);continue
        key=p['stage']
        if key in ('input_prepare','sampling_verify','sampling_output'):
            role=p.get('role');key+=':'+(role if role in ('target','draft') else 'all')
        index=indices.get(key,indices['other_activity_in_window']);parent=CHILDREN[index]['parent']
        for a,b in p['intervals']:
            if not 0<=a<=b<=span:return unavailable('阶段区间超出观察窗口')
            if a==b:continue
            changes[a].append((index,1));changes[b].append((index,-1));active.append((a,b));envelopes[parent].append((a,b))
    busy=merge(active)
    if merge(free)!=subtract([(0,span)],busy):return unavailable('Free 与活动区间补集不一致')
    if sum(b-a for a,b in busy)!=cycle['active_window_ns']:return unavailable('阶段活动与设备活动总量不一致')
    model_bounds={key:(min(a for a,b in spans),max(b for a,b in spans)) for key,spans in envelopes.items() if spans}
    def gap_position(point):
        t=model_bounds.get('target',(bounds[0],bounds[1]));d=model_bounds.get('draft',(bounds[2],bounds[3]))
        if point<t[0]:return 0
        if point<t[1]:return 1
        if point<d[0]:return 2
        if point<d[1]:return 3
        return 4
    cells=defaultdict(lambda:[0,0.0]);counts=[0]*len(CHILDREN);mask=0;previous=0
    for point,updates in sorted(changes.items()):
        if point>previous:
            region=min(4,bisect.bisect_right(edges,previous)-1)
            width=edges[region+1]-edges[region];duration=point-previous
            gap=gap_position(previous) if not mask else -1
            cell=cells[region,mask,gap];cell[0]+=duration
            cell[1]+=duration*((previous+point)/2-edges[region])/width
        for index,delta in updates:
            counts[index]+=delta
            if counts[index]:mask|=1<<index
            else:mask&=~(1<<index)
        previous=point
    return dict(available=True,cells=[[r,m,g,*v] for (r,m,g),v in sorted(cells.items())])


def summarize_trace(records):
    n=len(records);eligible=[r for r in records if r.get('mean_trace',{}).get('available')]
    reason=next((r.get('mean_trace',{}).get('reason','缺少阶段时间线证据') for r in records if not r.get('mean_trace',{}).get('available')),None)
    required=('target','draft','sampling','input','free')
    missing=any(r['metrics'].get(k) is None for r in records for k in required)
    if not n or len(eligible)!=n or missing:
        return dict(available=False,sample_count=n,eligible_count=len(eligible),reason=reason or ('当前阶段未覆盖全部所选样本' if missing else '当前范围没有周期样本'))
    buckets={}
    for r in records:
        for region,mask,gap,duration,moment in r['mean_trace']['cells']:
            row=buckets.setdefault((region,mask,gap),dict(region=region,mask=mask,gap=gap,sum_ns=0,position_mass=0.0,count=0,max_sample=None))
            row['sum_ns']+=duration;row['position_mass']+=moment;row['count']+=1
            if row['max_sample'] is None or duration>row['max_sample']['value']:
                row['max_sample']=dict(rank_id=r['rank_id'],cycle_id=r['cycle_id'],value=duration)
    ordered=sorted(buckets.values(),key=lambda b:(b['region'],b['position_mass']/b['sum_ns'],b['mask'],b['gap']))
    segments=[];cursor=0.0;totals={r['key']:0.0 for r in ROWS};envelopes={};overlap=0.0
    for b in ordered:
        duration=b['sum_ns']/n;parents=sorted({d['parent'] for d in CHILDREN if b['mask']&d['bit']})
        if not parents:parents=['free']
        segment=dict(region=b['region'],mask=b['mask'],gap=b['gap'],start_ns=cursor,end_ns=cursor+duration,duration_ns=duration,
                     count=b['count'],max_sample=b['max_sample'],parents=parents)
        segments.append(segment)
        for parent in parents:
            totals[parent]+=duration
            if parent not in envelopes:envelopes[parent]=[cursor,cursor+duration]
            else:envelopes[parent][1]=cursor+duration
        if len(parents)>1:overlap+=duration
        cursor+=duration
    return dict(available=True,sample_count=n,eligible_count=n,duration_ns=cursor,segments=segments,totals=totals,envelopes=envelopes,overlap_ns=overlap)
