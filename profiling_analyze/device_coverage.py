"""Export task coverage and per-step complements on the device's own clock."""
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .phase_analysis import ACTIVE_TASKS, CONTROL_TASKS, merge, subtract, task_kind
from .supplementary import file_info


def ns(raw):
    value = Decimal(str(raw).strip()) * 1000
    if not value.is_finite() or value < 0:
        raise ValueError('nonnegative finite timestamp required')
    return int(value)


def collect_metadata(profile):
    result = dict(status='not_collected', records=[], sources=[])
    for path in sorted(Path(profile).parent.glob('PROF*/device_*/info.json.*')):
        if path.name.endswith('.done'):
            continue
        source = file_info(path)
        result['sources'].append(source)
        try:
            if source['size_bytes'] > 1024 * 1024:
                raise ValueError('device metadata exceeds 1 MiB')
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            result['records'].append(dict(source=source, driver_version_raw=data.get('drvVersion'),
                cann_version=data.get('cannVersion'), devices=data.get('DeviceInfo'),
                status='available', policy='Original metadata fields; no inferred driver release, frequency units or peak performance.'))
        except (ValueError, UnicodeError, AttributeError) as exc:
            result['records'].append(dict(source=source, status='invalid', reason=str(exc)))
    if result['records']:
        result['status'] = 'available' if all(r['status'] == 'available' for r in result['records']) else 'partial'
    return result


def task_coverage(profile, rows):
    path = Path(profile) / 'task_time.csv'
    result = dict(status='not_collected', path=str(path.resolve()), samples=[], issues=[],
                  policy='Window is first-to-last uniquely owned active device task. Activity includes every exported stream, including unowned/other-step tasks. Control waits and model envelopes are excluded. This is export-task coverage, not hardware-wide utilization certification.')
    if not path.is_file():
        return result
    result['source'] = file_info(path)
    records, types, invalid = [], Counter(), 0
    required = {'Device_id', 'kernel_type', 'stream_id', 'task_id', 'task_start(us)', 'task_stop(us)'}
    try:
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            if not required <= set(reader.fieldnames or []) or len(reader.fieldnames) != len(set(reader.fieldnames)):
                result.update(status='unsupported_schema', reason='task_time_columns_missing_or_duplicate')
                return result
            for line, row in enumerate(reader, 2):
                try:
                    if None in row:
                        raise ValueError('surplus CSV columns')
                    a, b = ns(row['task_start(us)']), ns(row['task_stop(us)'])
                    if b < a:
                        raise ValueError('negative task duration')
                    kind = row['kernel_type'].strip()
                    records.append(dict(start_ns=a, end_ns=b, task_type=kind, stream_id=str(row['stream_id']),
                        task_id=str(row['task_id']), device_id=str(row['Device_id']), csv_line=line))
                    types[kind] += 1
                except (ValueError, InvalidOperation, TypeError) as exc:
                    invalid += 1
                    if len(result['issues']) < 20:
                        result['issues'].append(dict(csv_line=line, reason=str(exc)))
    except (UnicodeError, csv.Error) as exc:
        result.update(status='invalid', reason=str(exc))
        return result
    if result['source'] != file_info(path):
        raise ValueError('Task CSV changed during read')
    devices = {r['device_id'] for r in records}
    from .device_identity import resolve_device
    identity = resolve_device(profile)
    result['identity'] = identity
    if identity['sources']:
        result['identity_source'] = identity['sources'][0]
    expected_device = identity['device_id'] if identity['status'] == 'verified' else None
    clocks = {r['clock_id'] for r in rows}
    unknown = set(types) - ACTIVE_TASKS - CONTROL_TASKS
    index = defaultdict(list)
    for row in rows:
        args = row['raw'].get('args', {})
        index[str(row['stream_id']), str(args.get('Task Id')), task_kind(row)].append(row)
    matched, used, mismatches = 0, set(), []
    for record in records:
        key = record['stream_id'], record['task_id'], record['task_type']
        matches = [r for r in index[key] if abs(r['start_ns']-record['start_ns']) <= 1 and abs(r['end_ns']-record['end_ns']) <= 1]
        if len(matches) == 1 and matches[0]['source_event_id'] not in used:
            used.add(matches[0]['source_event_id'])
            matched += 1
        elif len(mismatches) < 20:
            mismatches.append(dict(csv_line=record['csv_line'], candidate_count=len(matches)))
    identity_matches = expected_device is not None and devices == {str(expected_device)}
    valid = bool(records) and not invalid and not unknown and identity_matches and len(clocks) == 1 and None not in clocks and matched == len(records) == len(rows)
    result.update(status='available' if valid else 'partial', row_count=len(records), invalid_row_count=invalid,
        trace_task_count=len(rows), matched_count=matched, unmatched_trace_count=len(rows)-len(used),
        task_type_counts=dict(types), unknown_task_types=sorted(unknown), device_ids=sorted(devices),
        clock_ids=sorted(clocks, key=str), mismatch_samples=mismatches,
        coverage_verified=valid, device_identity_verified=identity_matches, matching_tolerance_ns=1)
    # Candidate complements remain useful evidence even if coverage cannot be certified.
    if len(clocks) != 1 or None in clocks:
        return result
    active = [r for r in rows if task_kind(r) in ACTIVE_TASKS]
    all_intervals = merge((r['start_ns'], r['end_ns']) for r in active)
    owned = defaultdict(list)
    for row in active:
        if row['owner']:
            owned[row['owner']].append(row)
    for sid, members in owned.items():
        a, b = min(r['start_ns'] for r in members), max(r['end_ns'] for r in members)
        gaps = subtract([(a, b)], all_intervals)
        gap_ns = sum(right-left for left, right in gaps)
        result['samples'].append(dict(step_id=sid, side='npu', stage='free',
            status='available' if valid else 'unavailable', duration_ns=gap_ns if valid else None,
            candidate_gap_ns=gap_ns, window_start_ns=a, window_end_ns=b, window_ns=b-a,
            active_union_ns=b-a-gap_ns, clock_id=next(iter(clocks)),
            intervals=[dict(start_ns=left, end_ns=right) for left, right in gaps],
            reason=('已导出任务口径的 Free；全 stream 任务与 task_time.csv 一一核验，窗口为本 Step 关联活动首尾。'
                    if valid else '设备任务覆盖尚未完全核验；候选间隙单列，不作为 Free。')))
    return result
