"""Layer partitions within canonical forwards, with explicit unassigned records."""
from collections import defaultdict
from .variants import aggregate, identity, descriptor

OUTSIDE = 'outside'


def layer_definitions(model):
    runtime = model.get('runtime_evidence', {})
    sources, config = runtime.get('sources', {}), runtime.get('derived_config', {})
    if (runtime.get('source_authority') != 'user_confirmed_runtime_tree'
            or sources.get('layer', {}).get('status') != 'reviewed_source_match'):
        return []
    result = []
    for scope, field in (('main', 'main_layer_count'), ('draft', 'dspark_layer_count')):
        count = config.get(field)
        if scope == 'draft' and sources.get('dspark', {}).get('status') != 'reviewed_source_match':
            continue
        if type(count) is not int or count <= 0:
            continue
        for index in range(count):
            result.append(dict(id=f'{scope}:{index}', scope=scope, layer_id=index,
                label=f'{scope} 第 {index+1} 层（layer_id={index}）',
                module_layer_id=index if scope=='main' else config.get('main_layer_count', 0)+index,
                basis='reviewed_runtime_layer_count_and_forward_marker_execution_order'))
    return result


def partition_forward(members, definitions):
    """Return one layer per complete interval; never split or duplicate kernels."""
    if not definitions:
        return {}, 'layer_configuration_unavailable', []
    streams = {r['stream_id'] for r in members if r['name']=='HcPre'}
    if len(streams) != 1:
        return {}, 'layer_marker_stream_not_unique', []
    stream = next(iter(streams))
    primary = sorted((r for r in members if r['stream_id']==stream), key=lambda r:(r['start_ns'],r['source_event_id']))
    opened, pairs = None, []
    for row in primary:
        if row['name']=='HcPre':
            if opened is not None:
                return {}, 'nested_layer_marker', []
            opened = row
        elif row['name']=='HcPost':
            if opened is None or row['end_ns'] < opened['start_ns']:
                return {}, 'unpaired_layer_marker', []
            pairs.append((opened, row))
            opened = None
    if opened is not None or len(pairs) != len(definitions)*2:
        return {}, 'layer_marker_count_mismatch', []
    windows = []
    for i, definition in enumerate(definitions):
        attention, moe = pairs[i*2:i*2+2]
        for (start, end), required in ((attention, ('KvQuantSparseAttnSharedkv',)),
                                      (moe, ('MoeDistributeDispatchV3','MoeDistributeCombineV3'))):
            names = [r['name'] for r in primary if start['start_ns'] <= r['start_ns'] < end['end_ns']]
            if any(names.count(name)!=1 for name in required):
                return {}, 'layer_attention_or_moe_marker_mismatch', []
        left, right = attention[0]['start_ns'], moe[1]['end_ns']
        if attention[1]['end_ns'] > moe[0]['start_ns'] or (windows and left < windows[-1]['end_ns']):
            return {}, 'overlapping_layer_boundaries', []
        clock = attention[0]['clock_id']
        if clock is None or any(r['clock_id']!=clock for pair in (attention,moe) for r in pair):
            return {}, 'layer_clock_unavailable', []
        windows.append(dict(partition=definition['id'],start_ns=left,end_ns=right,clock_id=clock,
                            marker_event_ids=[r['source_event_id'] for pair in (attention,moe) for r in pair]))
    assignment, unresolved = {}, []
    for row in members:
        # Synchronization waits may cross layers; they are not operator kernels.
        if not row['operator']:
            continue
        candidates = [w for w in windows if row['clock_id']==w['clock_id']
                      and w['start_ns']<=row['start_ns'] and row['end_ns']<=w['end_ns']]
        if len(candidates)==1:
            assignment[row['source_event_id']] = candidates[0]['partition']
        elif (row['clock_id']!=windows[0]['clock_id'] or
              any(row['start_ns']<w['end_ns'] and row['end_ns']>w['start_ns'] for w in windows)):
            unresolved.append(row['source_event_id'])
    return assignment, 'cross_layer_or_clock_ambiguity' if unresolved else None, windows


def build_layer_samples(rows, kernels, ordered, model):
    definitions = layer_definitions(model)
    by_forward, assigned, invalid, windows = defaultdict(list), {}, set(), []
    forward_status = []
    for row in rows:
        if row['owner'] and row['scope'] in ('main','draft') and len(row['device_forward_ids'])==1:
            by_forward[row['device_forward_ids'][0]].append(row)
        elif row['owner'] and row['scope'] in ('main','draft') and row['operator']:
            invalid.add((row['owner'],row['scope']))
    for fid, members in by_forward.items():
        scope = members[0]['scope']
        mapping, reason, intervals = partition_forward(members,[d for d in definitions if d['scope']==scope])
        assigned.update(mapping)
        if reason:
            invalid.update((r['owner'],scope) for r in members)
        forward_status.append(dict(forward_id=fid,scope=scope,status='unavailable' if reason else 'available',reason=reason))
        windows.extend(dict(forward_id=fid,**w) for w in intervals)
    matched = {k['source_event_id']:k for k in kernels if k['status']=='matched'}
    by_step = defaultdict(list)
    for row in rows:
        if row['owner'] and row['scope'] in ('main','draft'):
            by_step[row['owner']].append(row)
    samples, unassigned = [], []
    for sid in ordered:
        for scope in ('model','main','draft'):
            roles = ('main','draft') if scope=='model' else (scope,)
            members = [r for r in by_step[sid] if r['scope'] in roles]
            expected = [r for r in members if r['operator']]
            by_partition = defaultdict(list)
            for row in expected:
                by_partition[assigned.get(row['source_event_id'], OUTSIDE)].append(row)
            partitions = [d['id'] for d in definitions if d['scope'] in roles]+[OUTSIDE]
            sums = defaultdict(int)
            for partition in partitions:
                selected = by_partition[partition]
                records = [matched[r['source_event_id']] for r in selected if r['source_event_id'] in matched]
                grouped = aggregate(records)
                for record in records:
                    sums[record['name']] += record['duration_ns']
                role = partition.split(':')[0]
                valid_boundaries = (partition==OUTSIDE or ((sid,role) not in invalid
                    and any(r['scope']==role for r in members)))
                samples.append(dict(step_id=sid,scope=scope,partition=partition,
                    complete=bool(members) and valid_boundaries and len(records)==len(selected),
                    expected_count=len(selected),matched_count=len(records),
                    operators=grouped))
            expected_sums = defaultdict(int)
            for row in expected:
                if row['source_event_id'] in matched:
                    expected_sums[row['name']] += matched[row['source_event_id']]['duration_ns']
                if scope!='model' and row['source_event_id'] not in assigned:
                    unassigned.append(dict(step_id=sid,scope=scope,source_event_id=row['source_event_id'],
                        name=row['name'],reason='invalid_or_ambiguous_layer_mapping' if (sid,scope) in invalid else 'outside_verified_layer_boundaries'))
            if dict(sums)!=dict(expected_sums):
                raise ValueError('Layer partitions do not conserve operator duration')
    return dict(definitions=definitions,samples=samples,forward_status=forward_status,windows=windows,
                unassigned=unassigned,partition_policy='whole unique kernels within HcPre(attention) to HcPost(MoE); includes inner gap; outside and ambiguous members retained separately')


def select_layer_samples(data, scope, layer):
    """Adapt layer partitions to the existing cross-rank operator aggregator."""
    if layer=='all':
        return data['samples'],1
    layers = data.get('layers',{})
    definitions = [d for d in layers.get('definitions',[]) if scope=='model' or d['scope']==scope]
    keys = [d['id'] for d in definitions] if layer=='average' else [layer]
    if layer not in ('average',OUTSIDE) and layer not in {d['id'] for d in definitions}:
        return [],1
    if not keys:
        return [],1
    samples = [s for s in layers.get('samples',[]) if s['scope']==scope and s['partition'] in keys]
    if layer!='average':
        return samples,1
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample['rank_id'],sample['step_id']].append(sample)
    result = []
    for (rank,sid), parts in grouped.items():
        ops = {}
        for part in parts:
            for row in part['operators']:
                op = ops.setdefault(identity(row),dict(**descriptor(row),duration_ns=0,count=0))
                op['duration_ns'] += row['duration_ns']
                op['count'] += row['count']
        result.append(dict(rank_id=rank,step_id=sid,scope=scope,
            complete=len(parts)==len(keys) and all(s['complete'] for s in parts),operators=list(ops.values())))
    return result,len(keys)
