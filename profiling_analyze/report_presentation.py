"""Report names derived from confirmed configuration and capture metadata."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from .supplementary import file_info


def capture_sessions(ranks):
    """Read only each input's sibling capture metadata, never a large trace."""
    groups = {}
    issues = []
    for rank in ranks:
        trace = rank.get('input', {}).get('trace', {}).get('path')
        if not trace:
            issues.append(dict(rank=rank['rank_id'], reason='capture metadata path unavailable'))
            continue
        profile = Path(trace).parent
        rank_dir = profile.parent if profile.name == 'ASCEND_PROFILER_OUTPUT' else profile
        hosts = sorted(rank_dir.glob('PROF*/host/start_info'))
        if len(hosts) != 1:
            issues.append(dict(rank=rank['rank_id'], reason='capture start metadata missing or ambiguous'))
            continue
        start_path = hosts[0]
        end_path = start_path.with_name('end_info')
        try:
            sources = [file_info(p) for p in (start_path, end_path)]
            start = json.loads(start_path.read_text(encoding='utf-8-sig'))['collectionDateBegin']
            end = json.loads(end_path.read_text(encoding='utf-8-sig'))['collectionDateEnd']
            if datetime.fromisoformat(start) > datetime.fromisoformat(end):
                raise ValueError('capture end precedes start')
            if sources != [file_info(p) for p in (start_path, end_path)]:
                raise ValueError('capture metadata changed during reading')
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(dict(rank=rank['rank_id'], reason=str(error)))
            continue
        # A capture directory identifies an input group, not a synchronized
        # cross-node interval. Retain every Rank's original wall-clock strings.
        groups.setdefault(str(rank_dir.parent.resolve()), []).append(
            dict(rank=str(rank['rank_id']), start=start, end=end, sources=sources))
    sessions = []
    for rows in groups.values():
        rows.sort(key=lambda r: int(r['rank']))
        ids = [int(r['rank']) for r in rows]
        label = str(ids[0]) if len(ids) == 1 else (
            f'{ids[0]}–{ids[-1]}' if ids == list(range(ids[0], ids[-1]+1)) else ', '.join(map(str, ids)))
        sessions.append(dict(rank_start=ids[0], rank_end=ids[-1], rank_label=label,
            start=min(r['start'] for r in rows), end=max(r['end'] for r in rows), ranks=rows))
    sessions.sort(key=lambda s: s['rank_start'])
    return sessions, issues


def _safe_component(value, limit=100):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '-', str(value))
    return re.sub(r'\s+', '-', value).strip(' .-_')[:limit]


def report_stem(value):
    """Keep short source names intact and retain parameter tags when shortening."""
    raw = str(value)
    stem = _safe_component(raw, limit=None)
    if len(stem) <= 59:
        return stem
    tags = [part for part in stem.split('_') if re.fullmatch(
        r'(?:e|dp|ep|bs|s|api)\d+(?:[-+]\d+)*|decode|prefill|\d{4,14}|ext', part, re.I)]
    suffix = '_'.join(tags)
    digest = hashlib.sha256(raw.encode('utf-8')).hexdigest()[:6]
    budget = 59 - len(suffix) - len(digest) - 2
    if budget > 0:
        return stem[:budget].rstrip('_-') + '_' + suffix + '_' + digest
    return stem[:52].rstrip('_-') + '_' + digest


def archive_report_stem(conditions):
    """Use declared archive identity for naming, without inferring configuration."""
    case = conditions.get('case', {})
    source = case.get('profiling_archive') or case.get('source_archive')
    if not source and re.search(r'_bs\d+_s\d+_', str(case.get('name', '')), re.I):
        source = case['name']
    if not source:
        return None
    name = str(source).replace('\\', '/').rsplit('/', 1)[-1]
    name = re.sub(r'\.(?:tar\.gz|tar\.bz2|tar\.xz|tgz|zip|tar|rar|7z)$', '', name, flags=re.I)
    return report_stem(name)


def build_presentation(conditions, ranks, sessions=(), issues=()):
    """Changing a case changes its name; analysis time never substitutes for capture time."""
    target = conditions.get('models', {}).get('target', {})
    model = (conditions.get('case', {}).get('model_name') or target.get('name')
             or target.get('_name_or_path') or target.get('model_type'))
    if model:
        model = {'deepseek_v4': 'DeepSeek V4'}.get(model, model)
    workload = conditions.get('workload', {})
    speculation = conditions.get('speculation', {})
    steps = speculation.get('num_speculative_tokens') if speculation.get('enabled') is not False else None
    step_tag = 'S'+str(steps) if steps is not None else None
    raw_phase = conditions.get('case', {}).get('phase') or workload.get('phase')
    phase = {'prefill': 'prefill', 'decode': 'decode', 'prefill/decode': 'prefill-decode',
             'prefill-decode': 'prefill-decode', 'mixed': 'prefill-decode'}.get(str(raw_phase).strip().lower(), 'phase-unknown')
    phase_title = {'prefill': 'Prefill', 'decode': 'Decode', 'prefill-decode': 'Prefill / Decode'}.get(phase, '阶段未确认')
    hardware = conditions.get('hardware', {}).get('name')
    batch = workload.get('batch_size')
    scope = workload.get('batch_scope')
    batch_tag = 'BS-unknown' if batch is None else 'BS'+str(batch)+{
        'per_dp': '-perDP', 'global': '-global', 'per_device': '-perNPU',
    }.get(scope, '-scope-unknown')
    batch_title = 'BS 未确认' if batch is None else 'BS'+str(batch)+{
        'per_dp': '（每 DP）', 'global': '（全局）', 'per_device': '（每 NPU）',
    }.get(scope, '（范围未确认）')
    starts = sorted(set(s['start'] for s in sessions))
    dates = sorted(set(datetime.fromisoformat(s).strftime('%Y-%m-%d') for s in starts))
    time_title = ' / '.join(datetime.fromisoformat(s).strftime('%Y-%m-%d %H:%M:%S') for s in starts) if starts else '采集时间未提供'
    stamps = []
    for start in starts:
        stamp = datetime.fromisoformat(start)
        stamps.append(stamp.strftime('%Y%m%d_%H%M%S') if not stamps or len(dates)>1 else stamp.strftime('%H%M%S'))
    # Windows-safe names; use the same timestamp precision as the page heading.
    stamps = list(dict.fromkeys(stamps))
    title_parts = [model or '模型未确认', phase_title, batch_title, hardware or '硬件未确认', 'Profiling '+time_title]
    file_parts = [model or 'model-unknown', phase, batch_tag, step_tag, hardware or 'hardware-unknown', 'profiling',
                  '_'.join(stamps) if stamps else 'capture-time-unavailable']
    filename = '_'.join(_safe_component(p) for p in file_parts if p)
    # Short file components avoid repeated long paths in Windows Downloads and
    # ZIP extraction. Full identity and Batch scope remain in the page title.
    model_alias = conditions.get('case', {}).get('filename_model')
    hardware_alias = conditions.get('hardware', {}).get('filename_name')
    if len(filename)+5 > 64 or model_alias or hardware_alias:
        short_model = _safe_component(model_alias or model or 'model')
        short_hardware = _safe_component(hardware_alias or hardware or 'hw-unk')
        if short_hardware.startswith('Ascend-'):
            short_hardware = short_hardware[len('Ascend-'):]
        short_batch = _safe_component('BS'+str(batch)) if batch is not None else 'BS-unk'
        compact_time = datetime.fromisoformat(starts[0]).strftime('%y%m%d%H%M%S') if starts else 'time-unknown'
        compact = [short_model[:8].rstrip('-'), {'prefill':'pre','decode':'dec','prefill-decode':'mix'}.get(phase,'unk'),
                   short_batch[:7], *([step_tag] if step_tag else []), short_hardware[:6].rstrip('-'), 'profiling', compact_time]
        if len(short_model)>8 or len(short_hardware)>6 or len(short_batch)>7 or len(starts)>1:
            compact.append(hashlib.sha256(filename.encode()).hexdigest()[:6])
        filename = '_'.join(compact)
    source_stem = archive_report_stem(conditions)
    if source_stem:
        filename = source_stem
    filename = report_stem(filename)
    return dict(schema_version=1, generated_by='profiling_analyze.report_presentation',
        title=' · '.join(str(p) for p in title_parts if p),
        filename=filename+'.html', zip_filename=filename+'.zip', phase=phase,
        capture_sessions=list(sessions), capture_time_issues=list(issues),
        conditions_sha256=hashlib.sha256(json.dumps(conditions,ensure_ascii=True,sort_keys=True).encode()).hexdigest(),
        time_source='host/start_info.collectionDateBegin and host/end_info.collectionDateEnd; original host wall clocks, not a synchronized cross-node interval')


def from_report(report, source_directory=None):
    """Retemplating can use saved evidence when the original capture is offline."""
    saved = report.get('presentation', {})
    path = Path(source_directory)/'report_presentation.json' if source_directory else None
    if not saved and path and path.is_file():
        saved = json.loads(path.read_text(encoding='utf-8'))
    if saved.get('capture_sessions'):
        sessions, issues = saved['capture_sessions'], saved.get('capture_time_issues', [])
    else:
        sessions, issues = capture_sessions(report['ranks'])
    return build_presentation(report['test_conditions'], report['ranks'], sessions, issues)
