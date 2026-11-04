"""Rank-local drilldowns over existing membership; no guessed stage timings."""
from collections import defaultdict
import re

from .attribution import union


STAGES = {
    'host': [('tokenizer', 'Tokenizer'), ('input_prepare', '输入准备'),
             ('dispatch', '算子下发'), ('output_return', '输出返回'), ('detokenizer', 'Detokenizer')],
    'npu': [('target', 'Target 模型执行时间'), ('draft', 'Draft 模型执行时间'),
            ('sampling_verify', 'Sampling/Verify 时间'), ('input_prepare', 'Input Prepare 时间'), ('free', 'Free 时间')],
}


def phase_catalog():
    return [dict(side=side, stage=key, label=label, status='unavailable', duration_ns=None,
                 reason=('缺少窗口内完整的设备任务记录及覆盖核验' if key == 'free' else
                         '缺少阶段起止时间或用途归属'))
            for side, phases in STAGES.items() for key, label in phases]


def host_dispatch(events, model):
    """Observed launch API intervals with existing unique runtime connection chains."""
    from .attribution import bounds
    device_owners = {r['source_index']: r for r in model['events']}
    grouped = defaultdict(dict)
    api_owners = defaultdict(set)
    for chain in model.get('association_chains', []):
        indices, owners = chain.get('source_indices', []), chain.get('cpu_step_ids', [])
        if chain.get('kind') != 'runtime_connection' or len(indices) != 3 or len(owners) != 1:
            continue
        device = device_owners.get(indices[-1], {})
        if device.get('cpu_step_ids') != owners or device.get('association_confidence') in ('conflict', 'unknown'):
            continue
        index = indices[1]
        event = events[index]
        # Submission APIs only. A forward, synchronization or generic ACL API is not dispatch.
        if event.get('ph') != 'X' or not re.fullmatch(
                r'AscendCL@(?:aclnn[A-Za-z0-9_]*|aclrtLaunchKernel[A-Za-z0-9_]*|aclrtMemcpyAsync|aclrtMemsetAsync|aclmdlExecuteAsync|aclmdlRIExecuteAsync)', event.get('name', '')):
            continue
        if str(event['name']).endswith('GetWorkspaceSize'):
            continue
        start, end = bounds(event)
        if end < start:
            continue
        grouped[owners[0]][index] = dict(start_ns=start, end_ns=end, pid=event.get('pid'), tid=event.get('tid'),
                                         source_event_id=f"{model['rank_id']}:event:{index}", name=event['name'])
        api_owners[index].add(owners[0])
    result = []
    for sid, items in grouped.items():
        items = {index: row for index, row in items.items() if len(api_owners[index]) == 1}
        if not items:
            continue
        threads = defaultdict(list)
        for row in items.values():
            threads[row['pid'], row['tid']].append((row['start_ns'], row['end_ns']))
        result.append(dict(step_id=sid, side='host', stage='dispatch', status='partial',
                           duration_ns=sum(union(intervals) for intervals in threads.values()),
                           intervals=list(items.values()),
                           reason='已关联下发 API 的线程内区间并集之和；按 runtime connection 推定 Step 归属，覆盖已观测调用'))
    return result


def _lanes(rows):
    """Merge only same-clock/stream/category intervals, retaining their real positions."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['clock_id'], row['stream_id'], row['category'])].append((row['start_ns'], row['end_ns']))
    result = []
    for (clock, stream, category), intervals in sorted(groups.items(), key=lambda pair: str(pair[0])):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        result.append(dict(clock_id=clock, stream_id=stream, category=category,
                           intervals=[dict(start_ns=a, end_ns=b) for a, b in merged]))
    return result


def build_drilldown(rows, kernels, model, config, hardware, catalog, layer_data=None):
    from .workload_data import _communication, _operators, _span
    from .operator_layers import build_layer_samples
    ordered = [s['cpu_step_id'] for s in sorted(model['steps'], key=lambda s: (s['execute_start_ns'], s['source_index']))]
    layers = layer_data if layer_data is not None else build_layer_samples(rows, kernels, ordered, model)
    by_step = defaultdict(list)
    by_forward = defaultdict(list)
    for row in rows:
        if row['owner']:
            by_step[row['owner']].append(row)
        if len(row['device_forward_ids']) == 1:
            by_forward[row['device_forward_ids'][0]].append(row)
    matched = {k['source_event_id']: k for k in kernels if k['status'] == 'matched'}

    def detail(members, sid, scope, window=None, include_operators=False):
        span = _span(members)
        metrics = _communication(members, [sid], scope, config, catalog)['metrics']
        # Memory counters and fused kernels do not establish exclusive memory time.
        metrics['memory_ns'] = dict(value=None, unit='ns', status='unavailable')
        metrics['free_ns'] = dict(value=None, unit='ns', status='unavailable')
        expected = [r for r in members if r['operator']]
        records = [matched[r['source_event_id']] for r in expected if r['source_event_id'] in matched]
        duration = window['end_ns'] - window['start_ns'] if window else span['span_ns']
        result = dict(step_id=sid, scope=scope, duration_ns=duration,
                      start_ns=window['start_ns'] if window else span['start_ns'],
                      end_ns=window['end_ns'] if window else span['end_ns'],
                      clock_id=span['clock_id'], metrics={k: dict(value=v['value'], unit=v['unit']) for k, v in metrics.items()},
                      lanes=_lanes(members), status='partial_observation',
                      expected_count=len(expected), matched_count=len(records))
        if include_operators:
            result['operators'] = _operators(records, expected, duration, hardware, catalog)
        return result

    step_details = []
    for sid in ordered:
        for scope in ('model', 'main', 'draft'):
            roles = ('main', 'draft') if scope == 'model' else (scope,)
            members = [r for r in by_step[sid] if r['scope'] in roles]
            step_details.append(detail(members, sid, scope))
    layer_calls = []
    valid_forwards = {f['forward_id'] for f in layers.get('forward_status', []) if f['status'] == 'available'}
    complete_partitions = {(s['step_id'], s['partition']) for s in layers.get('samples', [])
                           if s['scope'] != 'model' and s['complete']}
    for window in layers.get('windows', []):
        if window['forward_id'] not in valid_forwards:
            continue
        members = [r for r in by_forward[window['forward_id']]
                   if r['clock_id'] == window['clock_id'] and window['start_ns'] <= r['start_ns']
                   and r['end_ns'] <= window['end_ns']]
        owners = {r['owner'] for r in members}
        if len(owners) != 1 or None in owners:
            continue
        sid = next(iter(owners))
        if (sid, window['partition']) not in complete_partitions:
            continue
        scope = window['partition'].split(':')[0]
        layer_calls.append(dict(partition=window['partition'], forward_id=window['forward_id'],
                                **detail(members, sid, scope, window, include_operators=True)))
    return dict(rank_id=model['rank_id'], steps=step_details, definitions=layers.get('definitions', []),
                calls=layer_calls, phase_catalog=phase_catalog(),
                policy='canonical membership unchanged; missing phase boundaries remain null; lanes are observed tasks, not certified whole-device coverage')


def fallback_drilldown(data):
    """Old reports retain real boundaries and metrics without fabricating task lanes."""
    steps = []
    for step in data.get('steps', []):
        for scope in ('model', 'main', 'draft'):
            view = next((v for v in data.get('views', []) if v['selection'] == step['step_id'] and v['scope'] == scope), {})
            span = step.get('scopes', {}).get(scope, {})
            steps.append(dict(step_id=step['step_id'], scope=scope,
                              duration_ns=span.get('span_ns', step.get(scope + '_span_ns')),
                              start_ns=span.get('start_ns', step.get(scope + '_start_ns')),
                              end_ns=span.get('end_ns', step.get(scope + '_end_ns')),
                              clock_id=span.get('clock_id', step.get('clock_id')),
                              metrics=view.get('metrics', {}), lanes=[], status='legacy_boundary_only'))
    return dict(rank_id=data.get('rank_id', (data.get('metadata') or {}).get('rank_id', 'local')),
                steps=steps, definitions=[], calls=[], phase_catalog=phase_catalog())
