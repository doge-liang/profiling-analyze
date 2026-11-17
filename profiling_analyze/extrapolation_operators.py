"""Selected-rank operator views and measured PMU, shared with device reports."""
import bisect
import csv
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re

from . import pmu_metrics
from .supplementary import file_info
from .extrapolation_stages import stage_evidence

SIGNATURE_FIELDS = ('name', 'op_type', 'input_shapes', 'output_shapes',
                    'input_dtypes', 'output_dtypes', 'stream_id', 'task_type')
CSV_FIELDS = ('Name', 'Type', 'Input Shapes', 'Output Shapes',
              'Input Data Types', 'Output Data Types', 'Stream ID', 'Accelerator Core')


def signature(record):
    return tuple(str(record.get(field) or '') for field in SIGNATURE_FIELDS)


def measured_resources(capture, measurement, references):
    """Keep whole calls inside reference layers and use device-template PMU math."""
    path = Path(capture['path'])
    if not path.is_file():
        return {}, '原始 CSV 不可用，资源指标保留缺测。'
    if file_info(path)['sha256'] != capture['sha256']:
        return {}, '原始 CSV 哈希与解析结果不一致，资源指标不可用。'
    windows = []
    for cycle in measurement.get('rounds', []):
        for layer in cycle.get('layers', []):
            group = (layer['role'], layer['attention'])
            if layer['layer'] in references.get(group, []):
                windows.append((int(layer['start_ns']), int(layer['end_ns']), group))
    windows.sort()
    starts = [window[0] for window in windows]
    observations = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [field.strip() for field in reader.fieldnames]
        for row in reader:
            try:
                start = int((Decimal(row.get('Start Time(us)', row.get('Start Time (us)', '')).strip()) * 1000).to_integral_value())
                duration = int((Decimal(row.get('Duration(us)', row.get('Duration (us)', '')).strip()) * 1000).to_integral_value())
            except (InvalidOperation, ValueError, AttributeError):
                continue
            index = bisect.bisect_right(starts, start) - 1
            if index < 0 or duration < 0 or start + duration > windows[index][1]:
                continue
            group = windows[index][2]
            values = [str(row.get(field) or '') for field in CSV_FIELDS]
            values[0] = str(row.get('Name') or row.get('Op Name') or '').strip()
            values[1] = values[1].strip()
            stream_id = str(row.get('Stream ID') or row.get('Stream Id') or row.get('stream_id') or '').strip()
            if re.fullmatch(r'[+-]?\d+', stream_id):
                stream_id = str(int(stream_id))
            values[-2] = {'N/A':'', 'None':'', 'null':''}.get(stream_id, stream_id)
            values[-1] = str(row.get('Task Type') or row.get('Accelerator Core') or '').strip()
            key = (group, tuple(values))
            identity = (start, duration, *(row.get(field, '') for field in
                ('Device_id', 'Model ID', 'Task ID', 'Stream ID', 'Context ID', 'Batch ID', 'Subtask ID')),
                tuple(values))
            sample = pmu_metrics.observation(row)
            conflicts = set()
            if identity in observations:
                old, conflicts = observations[identity][1:]
                for field, (left, right) in enumerate(zip(old, sample)):
                    for component, (a, b) in enumerate(zip(left, right)):
                        if a is not None and b is not None and a != b:
                            conflicts.add((field, component))
                        sample[field][component] = a if b is None else b
                    if (field, 1) in conflicts or (field, 2) in conflicts:
                        conflicts.update({(field, 1), (field, 2)})
                for field, component in conflicts:
                    sample[field][component] = None
            observations[identity] = (key, sample, conflicts)
    accumulators = {}
    counts = {}
    for key, sample, _ in observations.values():
        accumulator = accumulators.setdefault(key, pmu_metrics.empty())
        pmu_metrics.add(accumulator, sample)
        counts[key] = counts.get(key, 0) + 1
    if file_info(path)['sha256'] != capture['sha256']:
        return {}, '原始 CSV 在资源统计期间发生变化，资源指标不可用。'
    output = {}
    for key, accumulator in accumulators.items():
        output[key] = dict(
            ratios=[row[2] / row[3] if row[3] else None for row in accumulator[:4]],
            times_us=[row[0] if row[1] else None for row in accumulator[:4]],
            coverage=[dict(time_calls=row[1], ratio_calls=row[4], cycles=row[3], total_calls=counts[key]) for row in accumulator[:4]])
    return output, None


def operator_evidence(document, canonical):
    output = {}
    native_by_name = {case['name']: case for case in document['cases']}
    for normalized in canonical:
        native = native_by_name[normalized['id']]
        method = next(item for item in native['projection']['layer_mean_methods'] if item['id']=='method1')
        groups = method.get('target_stage_breakdowns', [])
        references = {(group['role'], group['attention']): group.get('reference_layers', []) for group in groups}
        capture = next((item for item in native.get('captures', []) if item['rank'] == normalized['rank']), None)
        measurement = next((item for item in native.get('measurements', []) if item['rank'] == normalized['rank']), {})
        resources, reason = measured_resources(capture, measurement, references) if capture and groups else ({}, '缺少参考层资源证据。')
        refined = {}
        if capture and groups:
            try:
                configured_model = native['config'].get('sample_model')
                model = {**(configured_model if isinstance(configured_model, dict) else {}), **native['source_model']}
                deployment = (native['config'].get('source_conditions') or {}).get('deployment') or {}
                if deployment.get('tp') == 1:
                    for local, total in (('local_num_attention_heads', 'num_attention_heads'),
                                         ('local_index_heads', 'index_n_heads')):
                        if model.get(total):
                            model.setdefault(local, model[total])
                refined = stage_evidence(capture, measurement, references, model)
            except (OSError, ValueError, KeyError, ArithmeticError) as error:
                refined = {key: dict(status='UNAVAILABLE', reason=str(error)) for key in references}
        views = []
        for group in groups:
            kind = group['attention']
            operators = {}
            stages = []
            for stage in group.get('stage_rows', []):
                stages.append(dict(key=stage['stage_key'], label=stage['label'], source_ms=stage['source_ms']))
                for kernel in stage.get('operator_breakdown', {}).get('kernels', []):
                    key = kernel['key']
                    measured = resources.get(((group['role'], kind), signature(kernel)), {})
                    operator = operators.setdefault(key, dict(key=key, name=kernel['name'],
                        signature={field: kernel.get(field) for field in SIGNATURE_FIELDS},
                        source_ms=0., modeled=None, **measured))
                    operator['source_ms'] += kernel['kernel_sum_ms']
                    if stage['stage_key'] in ('dispatch', 'combine') and re.search(r'MoeDistribute' + stage['stage_key'], kernel['name'], re.I):
                        operator['modeled'] = stage['stage_key']
                    if stage['stage_key'] == 'experts' and re.search(r'GroupedMatmul|Ggmm', kernel['name'], re.I):
                        operator['modeled'] = 'gmm'
            reference = normalized['methods'][0]['types'][kind]
            modeled_totals = {key: math.fsum(row['source_ms'] for row in operators.values() if row['modeled'] == key)
                              for key in ('gmm', 'dispatch', 'combine')}
            matched = {key: reference[key] is not None and math.isclose(modeled_totals[key], reference[key], rel_tol=1e-7, abs_tol=1e-7)
                       for key in modeled_totals}
            for operator in operators.values():
                if operator['modeled'] and not matched[operator['modeled']]:
                    operator['modeled'] = None
            resource_available=any(value is not None for row in operators.values()
                                   for value in [*row.get('ratios',[]),*row.get('times_us',[])])
            detail = refined.get((group['role'], kind), {})
            if detail.get('status') == 'MATCHED' and math.isclose(
                    math.fsum(row['source_ms'] for row in detail['stages']), reference['wall'], abs_tol=1e-7):
                stages = detail.get('expanded_stages', detail['stages'])
            elif detail.get('status') == 'MATCHED':
                detail = dict(status='UNAVAILABLE', reason='新阶段合计未闭合到已核验的参考层均值')
            views.append(dict(kind=kind, role=group['role'], reference_layers=group.get('reference_layers', []),
                reference_samples=group.get('layer_round_samples', group.get('rounds')),
                reference_layer_round_samples=len(measurement.get('rounds', []))*len(group.get('reference_layers', [])),
                operators=list(operators.values()), stages=stages, stage_detail=detail, matched=matched,
                resource_status='MEASURED' if resource_available else 'UNAVAILABLE',
                resource_reason=reason or (None if resource_available else '当前参考范围缺少可用 PMU 指标。')))
        output[normalized['id']] = dict(rank=normalized['rank'], groups=views,
            source=capture, resource_basis='实测参考层原始 CSV，复用设备模板 pmu_metrics 的周期加权活动占比及独立流水线时间')
    return output
