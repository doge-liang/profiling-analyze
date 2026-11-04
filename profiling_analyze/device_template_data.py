"""Approved report template fed exclusively by audited rank-local evidence."""
import bisect
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from .device_overview import GROUPS, period_record
from .device_mean_trace import DEFINITIONS
from .phase_analysis import ACTIVE_TASKS, merge, subtract
from .supplementary import SIGNATURES, file_info
from . import pmu_metrics

SCHEMA = 'device-template/1'
RATIO_FIELDS = ('aic_mac_ratio', 'aiv_vec_ratio', 'aic_mte2_ratio', 'aiv_mte2_ratio')
TIME_FIELDS = ('aic_mac_time(us)', 'aiv_vec_time(us)', 'aic_mte2_time(us)', 'aiv_mte2_time(us)')
MEMORY_FIELDS = ('aic_mte2_time(us)', 'aiv_mte2_time(us)', 'aic_mte3_time(us)',
                 'aiv_mte3_time(us)', 'aic_mte1_time(us)', 'aic_fixpipe_time(us)')
# Keep the existing component indices stable for saved operator views.
TIME_FIELDS += tuple(f for f in MEMORY_FIELDS if f not in TIME_FIELDS)
MODEL_STAGES = {role: set(GROUPS[role]) for role in ('target', 'draft')}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c').replace('&', '\\u0026')


def length(spans):
    return sum(b-a for a, b in merge(spans))


def intersect(left, right):
    left, right = merge(left), merge(right)
    result = []; i = j = 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if b > a:
            result.append((a, b))
        if left[i][1] <= right[j][1]: i += 1
        else: j += 1
    return result


class Intervals:
    def __init__(self, spans):
        self.spans = merge(spans)
        self.ends = [b for a, b in self.spans]

    def clip(self, a, b):
        out = []
        for i in range(bisect.bisect_right(self.ends, a), len(self.spans)):
            x, y = self.spans[i]
            if x >= b: break
            out.append((max(a, x), min(b, y)))
        return out


def resource_view(rows, a, b, all_activity, verified):
    """Independent computation, communication-related tasks; memory stays unknown."""
    groups = {'compute': [], 'comm': [], 'transfer': []}
    for e in rows:
        x, y = max(a, e['a']), min(b, e['b'])
        if y <= x: continue
        if e['category'] in ('fused_communication', 'device_collective'): key = 'comm'
        elif e['category'] == 'compute': key = 'compute'
        elif e['kind'] == 'MEMCPY_ASYNC' or e['category'] == 'device_copy_unknown': key = 'transfer'
        else: continue
        groups[key].append((x-a, y-a))
    groups = {k: merge(v) for k, v in groups.items()}
    free = subtract([(a, b)], all_activity.clip(a, b)) if verified else []
    groups['free'] = [(x-a, y-a) for x, y in free]
    groups['overlap'] = intersect(groups['compute'], groups['comm'])
    times = {k: length(v) for k, v in groups.items()}
    times['memory'] = None
    if not verified: times['free'] = None
    # A mean layout may include other activity. Its time advances the shared axis,
    # but it is never mislabelled computation, memory, communication or Free.
    cells = defaultdict(lambda: [0, 0.0])
    changes = defaultdict(list)
    duration = b-a
    for bit, key in ((1, 'compute'), (2, 'comm'), (4, 'transfer'), (8, 'free')):
        for x, y in groups[key]:
            changes[x].append((bit, 1)); changes[y].append((bit, -1))
    changes[0]; changes[duration]
    current = Counter(); previous = 0; mask = 0
    for point, updates in sorted(changes.items()):
        if point > previous:
            cell = cells[mask]; width = point-previous
            cell[0] += width; cell[1] += width*(previous+point)/2/max(1, duration)
        for bit, change in updates:
            current[bit] += change
            if current[bit]: mask |= bit
            else: mask &= ~bit
        previous = point
    return dict(duration_ns=duration, times=times, intervals=groups,
                cells=[[m, v[0], v[1]] for m, v in sorted(cells.items())],
                synchronous_ns=None, asynchronous_hidden_ns=None)


def finite(value):
    try: n = float(value)
    except (TypeError, ValueError): return None
    return n if math.isfinite(n) and n >= 0 else None


def memory_summary(rows, kernels, a=None, b=None):
    """Independent pipeline times and matching-core cycle-weighted ratios."""
    return pmu_metrics.summarize(rows, kernels, a, b)


def read_rank(source, rank):
    folder = Path(source)/'ranks'/rank['rank_id']
    sources = [file_info(folder/name) for name in ('device_events.csv', 'kernels.csv', 'supplementary_data.json')]
    events = []
    with (folder/'device_events.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['task_type'] not in ACTIVE_TASKS: continue
            events.append(dict(id=row['event_id'], index=int(row['source_index']), name=row['name'],
                a=int(row['start_ns']), b=int(row['end_ns']), stream=row['stream'],
                kind=row['task_type'], category=row['category'], cycle=row['cycle_id'],
                role=row['role'], stage=row['stage'], layer=int(row['layer']) if row['layer'] else None))
    events.sort(key=lambda e: (e['a'], e['index']))
    if len(events) != rank['stats']['active_event_count']:
        raise ValueError('Active task count changed: '+rank['rank_id'])
    by_id = {e['id']: e for e in events}
    variants = []; variant_ids = {}; kernels = {}; inputs = []
    entries = {c[role]['entry_event_id']: (c['cycle_id'], role) for c in rank['stats']['cycles']
               for role in ('target', 'draft') if c.get(role)}
    with (folder/'kernels.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            e = by_id.get(row['source_event_id'])
            if e is None: raise ValueError('Kernel without active source task')
            raw = json.loads(row['raw']); signature = [raw.get(f, '') for f in SIGNATURES]
            key = (row['name'], tuple(signature))
            if key not in variant_ids:
                variant_ids[key] = len(variants)
                variants.append(dict(name=row['name'], signature=signature,
                    category=e['category'], mfu=None, communication_bytes=None))
            # Rows retain their source interval; never use rounded JS absolute times.
            kernels[e['id']] = [variant_ids[key], int(row['end_ns'])-int(row['start_ns']),
                [finite(raw.get(f)) for f in RATIO_FIELDS], [finite(raw.get(f)) for f in TIME_FIELDS],
                int(row['csv_line']), pmu_metrics.observation(raw)]
            if e['id'] in entries:
                cycle, role = entries[e['id']]
                fields = [str(v).strip('"').split(';') for v in signature[:3]]
                # GatherV2 receives weight, indices, axis. The weight matrix is
                # not a model input_ids tensor. Incomplete signatures stay absent.
                if any(len(v) < 2 for v in fields) or fields[1][1] not in ('INT32', 'INT64', 'DT_INT32', 'DT_INT64'):
                    continue
                inputs.append(dict(cycle_id=cycle, role=role, parameter='input_ids',
                    boundary='Embedding 消费边界', shape=fields[0][1], dtype=fields[1][1],
                    format=fields[2][1], source_event_id=e['id'], csv_line=int(row['csv_line']),
                    model_boundary_dtype=None, effective_tokens=None))
    if len(kernels) != rank['input']['kernel_rows']:
        raise ValueError('Kernel row count mismatch')
    for before in sources:
        if file_info(before['path']) != before: raise ValueError('Source changed during template preparation')
    portable_sources = [dict(s, path=os.path.relpath(s['path'], source).replace('\\', '/')) for s in sources]
    return events, variants, kernels, inputs, portable_sources


def summarize_ops(rows, kernels):
    result = {}
    for e in rows:
        kernel = kernels.get(e['id'])
        if kernel is None: continue
        vid, duration, ratios, times, line = kernel[:5]
        bucket = result.setdefault(vid, [0, 0, None, 0, [[0.0, 0] for _ in ratios], [[0.0, 0] for _ in times], e['id'], line])
        bucket[0] += 1; bucket[1] += duration
        bucket[2] = duration if bucket[2] is None else min(bucket[2], duration)
        bucket[3] = max(bucket[3], duration)
        for values, into in ((ratios, bucket[4]), (times, bucket[5])):
            for i, value in enumerate(values):
                if value is not None: into[i][0] += value; into[i][1] += 1
    return [[vid, *v] for vid, v in sorted(result.items())]


def rank_payload(source, rank, conditions=None, estimation_context=None):
    events, variants, kernels, inputs, sources = read_rank(source, rank)
    origin = min(e['a'] for e in events)
    activity = Intervals((e['a'], e['b']) for e in events)
    verified = rank['validation']['task_coverage']
    event_ends = []
    # Prefix maximum permits exact overlap queries even for nested tasks.
    end = 0
    for e in events:
        end = max(end, e['b']); event_ends.append(end)
    def window(a, b):
        out = []
        for i in range(bisect.bisect_right(event_ends, a), len(events)):
            e = events[i]
            if e['a'] >= b: break
            if e['b'] > a: out.append(e)
        return out
    owned = defaultdict(list)
    for e in events: owned[e['cycle']].append(e)
    periods = []; calls = []; flow = []
    name_ids = {}; names = []
    for e in events:
        if e['name'] not in name_ids: name_ids[e['name']] = len(names); names.append(e['name'])
        flow.append([e['a']-origin, e['b']-e['a'], e['stream'], name_ids[e['name']], e['index'],
                     e['cycle'], e['role'], e['stage'], e['layer'], e['category']])
    for cycle in rank['stats']['cycles']:
        a, b = int(cycle['start_ns']), int(cycle['end_ns'])
        view = resource_view(window(a, b), a, b, activity, verified)
        view['memory_pipeline'] = memory_summary(window(a, b), kernels, a, b)
        if view['times']['free'] != cycle['free_ns']:
            raise ValueError('Step Free changed: '+cycle['cycle_id'])
        periods.append(dict(cycle_id=cycle['cycle_id'], ordinal=cycle['ordinal'], start_ns=str(a),
            offset_ns=a-origin, duration_ns=b-a, phases=cycle['phases'], resources=view))
        members = owned[cycle['cycle_id']]
        for role in ('target', 'draft'):
            role_rows = [e for e in members if e['role'] == role and e['stage'] in MODEL_STAGES[role]]
            selections = [('whole', role_rows), ('logits', [e for e in role_rows if e['stage'] == role+'_logits'])]
            selections += [('layer:'+str(layer), [e for e in role_rows if e['layer'] == layer])
                           for layer in sorted({e['layer'] for e in role_rows if e['layer'] is not None})]
            for group, rows in selections:
                if not rows: continue
                x, y = min(e['a'] for e in rows), max(e['b'] for e in rows)
                resources = resource_view(rows, x, y, activity, verified)
                resources['memory_pipeline'] = memory_summary(rows, kernels)
                calls.append(dict(cycle_id=cycle['cycle_id'], ordinal=cycle['ordinal'], role=role,
                    group=group, offset_ns=x-origin, resources=resources,
                    pmu_operators=pmu_metrics.by_operator(rows, kernels),
                    operators=summarize_ops(rows, kernels)))
    supplementary = json.loads((Path(source)/'ranks'/rank['rank_id']/'supplementary_data.json').read_text(encoding='utf-8'))
    apis = supplementary['sources'].get('apis', {})
    payload = dict(schema_version=SCHEMA, rank_id=rank['rank_id'], origin_ns=str(origin),
        periods=periods, calls=calls, names=names, events=flow, variants=variants, inputs=inputs,
        ratio_fields=list(RATIO_FIELDS), component_time_fields=list(TIME_FIELDS),
        host_apis=apis, sources=sources, validation=rank['validation'],
        coverage=dict(active_tasks=len(events), kernel_rows=len(kernels), resource_fields='exported raw values'))
    payload['pmu_schema'] = pmu_metrics.SCHEMA
    payload['pmu_fields'] = pmu_metrics.FIELDS
    from .mfu_estimates import augment_payload
    return augment_payload(payload, conditions or {}, estimation_context)


def export(report, directory, source_directory=None, *, analysis_scope='npu'):
    if analysis_scope not in ('npu', 'host_npu'):
        raise ValueError('analysis_scope must be npu or host_npu')
    directory = Path(directory); source = Path(source_directory or directory)
    ids = [r['rank_id'] for r in report['ranks']]
    if len(ids) != len(set(ids)) or any(not isinstance(r, str) or not r.isascii() or not r.isdigit() for r in ids):
        raise ValueError('Unique nonnegative ASCII Rank IDs required')
    directory.mkdir(parents=True, exist_ok=True)
    records = []; ranks = []; all_sources = []
    for rank in report['ranks']:
        rid = rank['rank_id']
        print('Connecting verified data for Rank '+rid, flush=True)
        payload = rank_payload(source, rank, report['test_conditions'], report.get('mfu_context'))
        folder = directory/'data'; folder.mkdir(exist_ok=True)
        asset = folder/('rank-'+rid+'.js')
        asset.write_text('window.registerReportRank('+json.dumps(rid)+','+encode(payload)+');', encoding='utf-8')
        all_sources.extend(payload['sources'])
        resource_times = {p['cycle_id']: p['resources']['times'] for p in payload['periods']}
        mfu_values = {p['cycle_id']: p['resources']['mfu'] for p in payload['periods']}
        for cycle in rank['stats']['cycles']:
            record = period_record(rid, cycle)
            record['resource_times'] = resource_times[cycle['cycle_id']]
            record['mfu'] = mfu_values[cycle['cycle_id']]
            records.append(record)
        ranks.append(dict(rank_id=rid, active_task_count=payload['coverage']['active_tasks'],
            kernel_count=payload['coverage']['kernel_rows'], identity=rank['device_identity']))
    conditions = report['test_conditions']
    ratio = conditions.get('models', {}).get('target', {}).get('compress_ratios', [])
    n = conditions.get('models', {}).get('target', {}).get('num_hidden_layers', 0)
    types = {str(i): {128: 'HCA', 4: 'CSA', 0: 'SWA'}.get(ratio[i], '未确认') for i in range(min(n, len(ratio)))}
    data = dict(schema_version=SCHEMA, analysis_scope=analysis_scope, conditions=conditions, ranks=ranks, records=records,
        pmu_methodology=pmu_metrics.methodology(),
        trace_definitions=DEFINITIONS, target_layer_types=types, validation=report['validation'],
        cross_rank_alignment=report.get('cross_rank_alignment'),
        source_report=os.path.relpath(source, directory).replace('\\', '/'),
        missing=dict(host_stages='缺少业务阶段与设备周期的完整关联',
            memory='纯访存墙钟耗时无法独立分离；已有 MTE2/MTE3 PMU 流水线时间单独统计',
            sync_async='尚未确认同步 / 异步通信语义；仅测量区间重叠',
            mfu='按 Shape 估算矩阵部分；未确定的分组/精度和非矩阵工作量单列',
            communication_bytes='通信字节与实际路由记录未完成解析'))
    (directory/'data'/'overview.js').write_text('window.REPORT_DATA='+encode(data)+';', encoding='utf-8')
    (directory/'pmu_methodology.json').write_text(json.dumps(pmu_metrics.methodology(),ensure_ascii=False,indent=2),encoding='utf-8')
    metadata = dict(schema_version=SCHEMA, analysis_scope=analysis_scope, rank_count=len(ranks), period_count=len(records),
        active_task_count=sum(r['active_task_count'] for r in ranks), kernel_count=sum(r['kernel_count'] for r in ranks),
        source_directory=os.path.relpath(source, directory).replace('\\', '/'), sources=all_sources, validation=report['validation'],
        missing_fields=data['missing'], policy='Original membership and absolute integer timestamps are preserved; no synthetic values or cross-Rank ordinal alignment.')
    (directory/'template_validation.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return data
