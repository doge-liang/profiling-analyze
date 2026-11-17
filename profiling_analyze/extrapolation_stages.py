"""Measured reference-layer stages using archived device anchors and business attribution."""
import bisect
import csv
from decimal import Decimal
import math
from pathlib import Path
import re
import statistics
from types import SimpleNamespace

from .extrapolation_attention_prepare import analyze_attention_prepare
from .supplementary import file_info

PREPARATION_FAMILIES = {
    'q_low_rank': 'qkv', 'q_expand': 'qkv', 'q_final': 'qkv',
    'window_kv_projection': 'qkv', 'window_kv_norm': 'qkv',
    'window_kv_rope': 'qkv', 'window_kv_cache': 'qkv',
    'attention_compress': 'compress',
    'indexer_query': 'indexer', 'indexer_key_cache': 'indexer', 'indexer_select': 'indexer',
}
PREPARATION_BUCKETS = (
    (('qkv',), 'QKV'),
    (('compress',), 'Compress'),
    (('indexer',), 'LightningIndexer'),
    (('qkv', 'compress'), 'QKV + Compress（并行）'),
    (('qkv', 'indexer'), 'QKV + LightningIndexer（并行）'),
    (('compress', 'indexer'), 'Compress + LightningIndexer（并行）'),
    (('qkv', 'compress', 'indexer'), 'QKV + Compress + Indexer（并行）'),
    (('other',), '其他准备与未归属记录'),
    ((), '无记录覆盖区间'),
)


def preparation_partition(intervals, left, right):
    """Partition the parent by simultaneously observed, confirmed business families."""
    events = {left: [], right: []}
    for key, start, end in intervals:
        start, end = max(left, start), min(right, end)
        if end <= start:
            continue
        family = PREPARATION_FAMILIES.get(key, 'other')
        events.setdefault(start, []).append((family, 1))
        events.setdefault(end, []).append((family, -1))
    active = dict.fromkeys(('qkv', 'compress', 'indexer', 'other'), 0)
    totals = {families: 0 for families, _ in PREPARATION_BUCKETS}
    cursor = left
    for timestamp in sorted(events):
        families = tuple(family for family in ('qkv', 'compress', 'indexer') if active[family])
        if not families and active['other']:
            families = ('other',)
        totals[families] += timestamp - cursor
        for family, change in events[timestamp]:
            active[family] += change
        cursor = timestamp
    if sum(totals.values()) != right-left or any(active.values()):
        raise ValueError('准备阶段分桶未闭合到原准备区间')
    return totals

UPSTREAM_COMMIT = '340f7fe14f9f472eff374d009ae7e9d73b17359c'
STAGES = (
    ('attention_hcpre', 'Attention HCPre'), ('attention_prepare', 'QKV / Compress / Indexer 准备'),
    ('attention', 'Attention 本体'), ('attention_output', 'Attention 输出投影与拷贝'),
    ('attention_post', 'Attention HCPost 与衔接'), ('moe_prepare', 'FFN HCPre 与路由准备'),
    ('dispatch', 'Dispatch'), ('experts', '专家计算与通信衔接'), ('combine', 'Combine'),
    ('ffn_output', '共享专家与 FFN 归并'), ('ffn_post', 'FFN HCPost'),
)


def layer_stages(layer, tasks):
    """Mirror the upstream eleven contiguous half-open anchor intervals."""
    left, right = int(layer['start_ns']), int(layer['end_ns'])
    inside = [task for task in tasks if left <= task.start_ns < right and task.end_ns > task.start_ns]
    pre = [task for task in inside if re.search(r'(?:^|_)HcPre(?:V\d+)?(?:_|$)', task.name, re.I)
           or re.search(r'(?:^|_)HcPre(?:V\d+)?(?:_|$)', task.op_type, re.I)]
    post = [task for task in inside if re.search(r'(?:^|_)HcPost(?:V\d+)?(?:_|$)', task.name, re.I)
            or re.search(r'(?:^|_)HcPost(?:V\d+)?(?:_|$)', task.op_type, re.I)]
    if len(pre) != 2 or len(post) != 2:
        raise ValueError('需要两个有序 HCPre / HCPost 对')

    def unique(pattern):
        found = [task for task in inside if re.search(pattern, task.name + ' ' + task.op_type, re.I)]
        if len(found) != 1:
            raise ValueError('阶段锚点缺失或不唯一 ' + pattern)
        return found[0]

    attention = unique(r'(?<![A-Za-z])(?:SparseAttnSharedkv|MixedQuantSparseFlashMla|SparseFlashAttention)(?![A-Za-z])')
    dispatch, combine = unique('MoeDistributeDispatch'), unique('MoeDistributeCombine')
    chain = [pre[0], attention, post[0], pre[1], dispatch, combine, post[1]]
    if pre[0].start_ns != left or post[1].end_ns != right or any(a.end_ns > b.start_ns for a, b in zip(chain, chain[1:])):
        raise ValueError('阶段锚点重叠、逆序或不符合原层边界')
    stamps = [left, pre[0].end_ns, attention.start_ns, attention.end_ns, post[0].start_ns,
              pre[1].start_ns, dispatch.start_ns, dispatch.end_ns, combine.start_ns,
              combine.end_ns, post[1].start_ns, right]
    rows = [dict(key=key, label=label, source_ms=(end-start)/1e6, start_ns=start, end_ns=end)
            for (key, label), start, end in zip(STAGES, stamps, stamps[1:])]
    if not math.isclose(math.fsum(row['source_ms'] for row in rows), (right-left)/1e6, abs_tol=1e-9):
        raise ValueError('阶段区间未闭合到原层耗时')
    return rows, left, attention.start_ns


def read_tasks(capture):
    path = Path(capture['path'])
    if file_info(path)['sha256'] != capture['sha256']:
        raise ValueError('原始 CSV 哈希与解析结果不符')
    tasks, seen = [], set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for index, row in enumerate(reader):
            start = int(Decimal(row['Start Time(us)']) * 1000)
            duration = int(Decimal(row['Duration(us)']) * 1000)
            identity = (start, duration, *(row.get(key, '') for key in
                ('Name', 'Type', 'Device_id', 'Model ID', 'Task ID', 'Stream ID', 'Context ID',
                 'Batch ID', 'Subtask ID', 'Input Shapes', 'Output Shapes', 'Input Data Types', 'Output Data Types')))
            if identity in seen:
                continue
            seen.add(identity)
            tasks.append(SimpleNamespace(start_ns=start, end_ns=start+duration, row_index=index,
                name=row.get('Name', ''), op_type=row.get('Type', ''), input_shapes=row.get('Input Shapes', ''),
                output_shapes=row.get('Output Shapes', ''), input_dtypes=row.get('Input Data Types', ''),
                output_dtypes=row.get('Output Data Types', ''), stream_id=row.get('Stream ID', '')))
    if file_info(path)['sha256'] != capture['sha256']:
        raise ValueError('阶段统计期间原始 CSV 发生变化')
    return sorted(tasks, key=lambda task: (task.start_ns, task.end_ns, task.row_index))


def stage_evidence(capture, measurement, references, model):
    """Use the same selected rank, retained cycles and reference layers as the estimator."""
    tasks = read_tasks(capture)
    starts = [task.start_ns for task in tasks]
    prefix_ends = []
    for task in tasks:
        prefix_ends.append(max(task.end_ns, prefix_ends[-1] if prefix_ends else task.end_ns))
    samples = {key: [] for key in references}
    errors = {key: [] for key in references}
    for cycle in measurement.get('rounds', []):
        for layer in cycle.get('layers', []):
            key = (layer['role'], layer['attention'])
            if layer['layer'] not in references.get(key, []):
                continue
            left, right = int(layer['start_ns']), int(layer['end_ns'])
            inside = tasks[bisect.bisect_right(prefix_ends, left):bisect.bisect_left(starts, right)]
            try:
                stages, prepare_left, prepare_right = layer_stages(layer, inside)
                prepare = analyze_attention_prepare(inside, prepare_left, prepare_right,
                    model=model, attention=layer['attention'],
                    scope=dict(rank=capture['rank'], round_id=cycle['round_id'], layer=layer['layer']),
                    include_intervals=True)
                prepare['partition'] = preparation_partition(
                    prepare.pop('attributed_intervals'), stages[1]['start_ns'], prepare_right)
                samples[key].append((stages, prepare))
            except (ValueError, KeyError, ArithmeticError) as error:
                errors[key].append(str(error))
    output = {}
    for key, windows in samples.items():
        expected = len(measurement.get('rounds', [])) * len(references[key])
        if errors[key] or len(windows) != expected or not windows:
            output[key] = dict(status='UNAVAILABLE', reason='。'.join(dict.fromkeys(errors[key])) or '参考层轮样本不完整')
            continue
        stages = [dict(key=stage_key, label=label,
            source_ms=statistics.fmean(window[0][index]['source_ms'] for window in windows))
            for index, (stage_key, label) in enumerate(STAGES)]
        partition = [dict(key='prepare_' + ('_'.join(families) or 'uncovered'), label=label,
            source_ms=statistics.fmean(window['partition'][families] for _, window in windows)/1e6)
            for families, label in PREPARATION_BUCKETS]
        partition = [row for row in partition if row['source_ms'] > 0]
        if not math.isclose(math.fsum(row['source_ms'] for row in partition), stages[1]['source_ms'], abs_tol=1e-9):
            raise ValueError('准备阶段分桶均值未闭合到原准备阶段')
        expanded_stages = [stages[0], *partition, *stages[2:]]
        preparation = []
        row_keys = list(dict.fromkeys(row['key'] for _, window in windows for row in window['rows']))
        for row_key in row_keys:
            rows = [next((row for row in window['rows'] if row['key'] == row_key), None) for _, window in windows]
            template = next(row for row in rows if row)
            known = [row for row in rows if row and row['status'] in ('MATCHED', 'UNASSIGNED')]
            not_applicable = all(row and row['status'] == 'NOT_APPLICABLE' for row in rows)
            complete = len(known) == expected
            summary = dict(key=row_key, label=template['label'], status='NOT_APPLICABLE' if not_applicable else 'MATCHED' if complete else 'UNKNOWN',
                known_samples=len(known), total_samples=expected, function_entries=template['function_entries'],
                reason='。'.join(dict.fromkeys(row.get('reason', '') for row in rows if row and row.get('reason'))))
            summary.update(kernel_count_mean=None, kernel_sum_ms=None, busy_union_ms=None, span_ms=None, p50_busy_ms=None, p90_busy_ms=None)
            if complete:
                summary['kernel_count_mean'] = statistics.fmean(row['kernel_count'] for row in known)
                for field in ('kernel_sum', 'busy_union', 'span'):
                    summary[field+'_ms'] = statistics.fmean(row[field+'_ns'] for row in known)/1e6
                busy = sorted(row['busy_union_ns']/1e6 for row in known)
                summary['p50_busy_ms'] = statistics.median(busy)
                position = (len(busy)-1)*.9
                lo = math.floor(position)
                summary['p90_busy_ms'] = busy[lo]+(busy[min(lo+1, len(busy)-1)]-busy[lo])*(position-lo)
            preparation.append(summary)
        output[key] = dict(status='MATCHED', stages=stages, expanded_stages=expanded_stages,
            preparation_partition=partition, preparation=preparation,
            samples=expected, upstream_commit=UPSTREAM_COMMIT,
            preparation_wall_ms=statistics.fmean(window['parent_wall_ns'] for _, window in windows)/1e6,
            preparation_busy_ms=statistics.fmean(window['recorded_busy_ns'] for _, window in windows)/1e6,
            preparation_uncovered_ms=statistics.fmean(window['uncovered_ns'] for _, window in windows)/1e6)
    return output
