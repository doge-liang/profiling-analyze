"""Independent pipeline PMU statistics; never a sum across hardware pipelines."""
import math

SCHEMA = 'pipeline-pmu/2'
# Compact accumulator: time_us, time_count, estimated_active_cycles, total_cycles,
# ratio_count. Each ratio numerator and denominator use exactly the same records.
FIELDS = [
    dict(key='aic_mac_time(us)', label='AIC MAC', ratio='aic_mac_ratio', cycles='aic_total_cycles'),
    dict(key='aiv_vec_time(us)', label='AIV Vector', ratio='aiv_vec_ratio', cycles='aiv_total_cycles'),
    dict(key='aic_mte2_time(us)', label='AIC MTE2', ratio='aic_mte2_ratio', cycles='aic_total_cycles'),
    dict(key='aiv_mte2_time(us)', label='AIV MTE2', ratio='aiv_mte2_ratio', cycles='aiv_total_cycles'),
    dict(key='aic_mte3_time(us)', label='AIC MTE3', ratio='aic_mte3_ratio', cycles='aic_total_cycles'),
    dict(key='aiv_mte3_time(us)', label='AIV MTE3', ratio='aiv_mte3_ratio', cycles='aiv_total_cycles'),
    dict(key='aic_mte1_time(us)', label='AIC MTE1', ratio='aic_mte1_ratio', cycles='aic_total_cycles'),
    dict(key='aic_fixpipe_time(us)', label='AIC Fixpipe', ratio='aic_fixpipe_ratio', cycles='aic_total_cycles'),
]


def number(value):
    try:
        n = float(value)
    except (ValueError, TypeError):
        return None
    return n if math.isfinite(n) and n >= 0 else None


def observation(raw):
    result = []
    for f in FIELDS:
        t, r, c = number(raw.get(f['key'])), number(raw.get(f['ratio'])), number(raw.get(f['cycles']))
        # An inactive core may have a zero-valued ratio but zero total cycles.
        if r is None or r > 1 or c is None or c <= 0 or not c.is_integer():
            r, c = None, None
        result.append([t, r, int(c) if c is not None else None])
    return result


def empty():
    return [[0.0, 0, 0.0, 0, 0] for _ in FIELDS]


def add(acc, values):
    for row, (time, ratio, cycles) in zip(acc, values):
        if time is not None:
            row[0] += time
            row[1] += 1
        if ratio is not None and cycles is not None:
            row[2] += ratio * cycles
            row[3] += cycles
            row[4] += 1


def finish(acc, eligible, excluded=0):
    fields = {}
    for f, row in zip(FIELDS, acc):
        fields[f['key']] = dict(total_us=row[0] if row[1] else None, valid_kernels=row[1],
            estimated_active_cycles=row[2] if row[4] else None,
            total_cycles=row[3], ratio_kernels=row[4],
            ratio=row[2]/row[3] if row[3] else None)
    return dict(schema_version=SCHEMA, fields=fields, eligible_kernels=eligible,
                excluded_boundary_kernels=excluded, total_ns=None,
                policy='Separate pipelines; ratio numerator reconstructed from rounded export ratio * matching core cycles')


def summarize(rows, kernels, a=None, b=None):
    acc = empty()
    eligible = excluded = 0
    for event in rows:
        kernel = kernels.get(event['id'])
        if kernel is None:
            continue
        if a is not None and (event['a'] < a or event['b'] > b):
            excluded += 1
            continue
        eligible += 1
        if len(kernel) > 5:
            values = kernel[5]
        else:
            # Legacy in-memory fixtures retain time samples, but cannot infer ratios.
            values = [[v, None, None] for v in kernel[3]]
        add(acc, values)
    return finish(acc, eligible, excluded)


def by_operator(rows, kernels):
    result = {}
    for event in rows:
        kernel = kernels.get(event['id'])
        if kernel is None:
            continue
        vid = str(kernel[0])
        acc = result.setdefault(vid, empty())
        values = kernel[5] if len(kernel) > 5 else [[v, None, None] for v in kernel[3]]
        add(acc, values)
    return result


def methodology():
    return dict(schema_version=SCHEMA, fields=FIELDS,
        time='Read each exported *_time(us) independently; sum only within the same field and scope.',
        ratio='R_p ~= sum(r_pj * C_core,j) / sum(C_core,j); AIC and AIV have separate cycle denominators.',
        ratio_precision='Approximate: raw instruction-event cycles are unavailable; exported ratios are rounded.',
        valid_time='Finite nonnegative numeric value including zero; unavailable values excluded.',
        valid_ratio='Finite ratio in [0,1] and positive integer matching-core total cycles; pairwise exclusion.',
        coverage='time_count / eligible_count as raw counts; ratio_count is shown separately when different.',
        model_layer_time='Mean of per-execution same-field totals over executions with that field; show sample counts.',
        step_scope='All matched device tasks wholly inside this Rank-local Step window; boundary-crossing tasks excluded.',
        model_layer_scope='Unique tasks assigned to the selected model/layer; no cross-role pooling.',
        aggregate_scope='Across selected calls, sum paired cycles rather than averaging percentages; no cross-Rank same-step inference.',
        excluded_interpretations=['wall-clock memory latency', 'HBM bandwidth utilization', 'whole-device utilization', 'sum of different pipeline percentages'],
        sources=[
            {'title':'CANN op_summary fields (Ascend 950 supported)', 'url':'https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/devaids/Profiling/atlasprofiling_16_0067.html'},
            {'title':'Ascend PipeUtilization fields', 'url':'https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md#pipeutilization-execution-time-and-ratios-of-compute-units-and-mtes'},
            {'title':'Ascend C independent hardware pipelines', 'url':'https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html'}])


def measurement_digest(payload):
    """Hash all non-PMU data without making a second copy of a large rank."""
    import hashlib
    import json
    saved=[]
    def remove(obj,key):
        if key in obj:saved.append((obj,key,obj.pop(key)))
    for key in ('pmu_schema','pmu_fields'):remove(payload,key)
    for item in [*payload['calls'],*payload['periods']]:
        remove(item['resources'],'memory_pipeline')
        remove(item,'pmu_operators')
    try:
        return hashlib.sha256(json.dumps(payload,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    finally:
        for obj,key,value in saved:obj[key]=value


def augment_existing(payload, csv_path):
    """Recompute PMU only from original CSV and retained task identities."""
    import bisect
    import csv
    import json
    from collections import defaultdict
    from .device_template_data import MODEL_STAGES
    from .supplementary import SIGNATURES
    rows=[dict(id=payload['rank_id']+':event:'+str(e[4]),a=e[0],b=e[0]+e[1],
               cycle=e[5],role=e[6],stage=e[7],layer=e[8]) for e in payload['events']]
    rows.sort(key=lambda e:(e['a'],int(e['id'].rsplit(':',1)[1])))
    ids={e['id'] for e in rows}
    variants={(v['name'],tuple(v['signature'])):i for i,v in enumerate(payload['variants'])}
    kernels={}
    with open(csv_path,encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle):
            eid=row['source_event_id']
            if eid not in ids:raise ValueError('PMU row does not match retained event: '+eid)
            raw=json.loads(row['raw'])
            vid=variants[(row['name'],tuple(raw.get(f,'') for f in SIGNATURES))]
            values=observation(raw)
            kernels[eid]=[vid,int(row['end_ns'])-int(row['start_ns']),[],[v[0] for v in values],int(row['csv_line']),values]
    if len(kernels)!=payload['coverage']['kernel_rows']:raise ValueError('PMU source row count changed')
    prefix=[]
    for e in rows:prefix.append(max(e['b'],prefix[-1] if prefix else e['b']))
    owned=defaultdict(list)
    for e in rows:
        if e['role'] in MODEL_STAGES and e['stage'] in MODEL_STAGES[e['role']]:
            owned[e['cycle'],e['role']].append(e)
    checks=0
    def replace_summary(item,selected,a=None,b=None):
        nonlocal checks
        old=item['resources']['memory_pipeline']
        new=summarize(selected,kernels,a,b)
        if old['eligible_kernels']!=new['eligible_kernels']:raise ValueError('PMU selection count changed')
        for key,value in old['fields'].items():
            actual=new['fields'][key]
            if value['valid_kernels']!=actual['valid_kernels']:raise ValueError('PMU time coverage changed: '+key)
            if (value['total_us'] is None)!=(actual['total_us'] is None):raise ValueError('PMU missingness changed')
            if value['total_us'] is not None and not math.isclose(value['total_us'],actual['total_us'],rel_tol=1e-10,abs_tol=1e-6):
                raise ValueError('PMU original field total changed: '+key)
        item['resources']['memory_pipeline']=new
        checks+=1
    for period in payload['periods']:
        a=period['offset_ns'];b=a+period['duration_ns']
        selected=[]
        for i in range(bisect.bisect_right(prefix,a),len(rows)):
            e=rows[i]
            if e['a']>=b:break
            if e['b']>a:selected.append(e)
        replace_summary(period,selected,a,b)
    for call in payload['calls']:
        selected=owned[call['cycle_id'],call['role']]
        group=call['group']
        if group=='logits':selected=[e for e in selected if e['stage']==call['role']+'_logits']
        elif group.startswith('layer:'):selected=[e for e in selected if str(e['layer'])==group.split(':')[1]]
        elif group!='whole':raise ValueError('Unknown PMU call group: '+group)
        replace_summary(call,selected)
        per_operator=by_operator(selected,kernels)
        for row in call['operators']:
            values=per_operator[str(row[0])]
            for old,new in zip(row[6],values):
                if old[1]!=new[1] or not math.isclose(old[0],new[0],rel_tol=1e-10,abs_tol=1e-6):
                    raise ValueError('Operator PMU time totals changed')
        call['pmu_operators']=per_operator
    payload['pmu_schema']=SCHEMA
    payload['pmu_fields']=FIELDS
    return dict(scope_checks=checks,kernel_rows=len(kernels),time_totals_unchanged=True,
                record_coverage_unchanged=True,ratio_formula=methodology()['ratio'])
