"""Cross-rank timing samples joined only by an explicit, evidenced step map.

The source workload reports and their rank-local canonical IDs stay unchanged.
No timestamp proximity or matching ordinal is treated as alignment evidence.
"""
import math
import json
from pathlib import Path


METRICS = (
    'duration_ns', 'busy_ns', 'communication_union_ns', 'host_duration_ns',
    'main_to_draft_gap_ns', 'main_internal_gap_ns', 'draft_internal_gap_ns',
)


def build_rank_overview(reports, alignment, reference_rank, selection=None):
    """Build the optional ``rank_overview`` report field.

    ``reports`` maps distinct physical rank identities to workload reports.
    ``alignment`` contains ``evidence`` (verified common ID or explicit user
    confirmation) and ``groups``: {step_id: reference canonical ID,
    rank_steps: {physical rank: local canonical ID}}. Omitted rank members
    remain missing. Overview excludes a group containing any rank's FIRST.
    """
    if reference_rank not in reports or not reports:
        raise ValueError('Reference rank must be present')
    pipeline = 'status_counts' in alignment
    description = alignment.get('description', alignment.get('evidence'))
    if pipeline:
        if selection is None or set(selection['rank_ids']) != set(reports):
            raise ValueError('Pipeline joins require their common step selection')
        confirmation = alignment.get('mapping_confirmation')
        description = ((confirmation['description']+'；') if confirmation else '') + 'DP 双阶段 AllReduce 区间、共同标识或显式映射用于对齐；统计使用通过独立筛选的共同轮次'
    elif not isinstance(description, str) or not description.strip():
        raise ValueError('Explicit cross-rank step mapping description is required')
    rank_ids = list(reports)
    if any(not isinstance(rank, str) or not rank for rank in rank_ids):
        raise ValueError('Physical rank identities must be nonempty strings')
    indices, firsts, sources, hashes = {}, {}, [], set()
    for rank, report in reports.items():
        meta = report['metadata']
        if not meta.get('trace_digest') or not meta.get('config_hash'):
            raise ValueError('Trace digest and communication configuration hash are required')
        hashes.add(meta['config_hash'])
        indices[rank] = {s['step_id']: s for s in report['steps']}
        if len(indices[rank]) != len(report['steps']):
            raise ValueError('Duplicate canonical step')
        firsts[rank] = meta.get('first_step_id')
        sources.append(dict(rank_id=rank, local_namespace=meta['rank_id'],
                            trace_digest=meta['trace_digest'], config_hash=meta['config_hash'],
                            step_count=len(indices[rank])))
    if len(hashes) != 1:
        raise ValueError('Communication configurations differ across ranks')
    if len({source['trace_digest'] for source in sources}) != len(sources):
        raise ValueError('The same trace cannot represent multiple physical ranks')
    used = {rank: set() for rank in rank_ids}
    groups, seen = [], set()
    selection_rows = {row['aligned_step_id']: row for row in selection['rows']} if pipeline else {}
    if pipeline and set(selection_rows) != {g['aligned_step_id'] for g in alignment['groups']}:
        raise ValueError('Selection groups differ from alignment')
    for group in alignment.get('groups', []):
        if pipeline:
            picked = selection_rows[group['aligned_step_id']]
            if picked['rank_steps'] != group['rank_steps'] or (picked['included'] and
                    (group['status'] != 'confirmed' or set(group['rank_steps']) != set(reports) or picked['exclusion_reasons'])):
                raise ValueError('Selection includes an invalid alignment group')
            sid = group['reference_step_id']
            if sid is None:
                continue
        else:
            picked = None
            sid = group['step_id']
        members = group['rank_steps']
        if sid in seen or sid not in indices[reference_rank] or members.get(reference_rank) != sid:
            raise ValueError('Alignment reference must be a unique reference canonical step')
        seen.add(sid)
        for rank, local in members.items():
            if rank not in indices or local not in indices[rank] or local in used[rank]:
                raise ValueError('Unknown or reused rank-local step in alignment')
            used[rank].add(local)
        excluded = any(local == firsts[rank] for rank, local in members.items())
        if picked is not None:
            excluded = excluded or not picked['included']
        groups.append(dict(step_id=sid, rank_steps=dict(members), excluded_from_overview=excluded,
                           **(dict(aligned_step_id=group['aligned_step_id'], alignment_status=group['status'],
                                   eligible=not excluded, exclusion_reasons=picked['exclusion_reasons']) if pipeline else {})))
    if not groups and not pipeline:
        raise ValueError('At least one evidenced step group is required')
    samples = []
    for rank, report in reports.items():
        pairs = set()
        for view in report['views']:
            sid, scope = view['selection'], view['scope']
            if sid == 'overview':
                continue
            if (sid, scope) in pairs or sid not in indices[rank] or scope not in ('model', 'main', 'draft'):
                raise ValueError('Invalid or duplicate rank-local timing view')
            pairs.add((sid, scope))
            metrics = {}
            for key in METRICS:
                metric = view.get('metrics', {}).get(key, {})
                value = metric.get('value')
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                          or not math.isfinite(value) or value < 0 or metric.get('unit') != 'ns'):
                    raise ValueError('Timing values must be finite nonnegative nanoseconds or null')
                metrics[key] = value
            samples.append(dict(rank_id=rank, step_id=sid, scope=scope, metrics=metrics))
    status = 'available' if any(not g['excluded_from_overview'] for g in groups) else 'no_eligible_steps'
    if (pipeline and status == 'no_eligible_steps'
            and not any(g['status'] in ('confirmed', 'conflict') for g in alignment['groups'])):
        status = 'pending'
    result = dict(status=status,
                reference_rank=reference_rank, rank_ids=rank_ids,
                alignment_description=description, aligned_steps=groups, samples=samples,
                sources=sources, unaligned_steps={rank: sorted(set(indices[rank])-used[rank]) for rank in rank_ids},
                table_policy='sum selected aligned steps within each rank, then sum/mean/max/min across complete ranks',
                trend_policy='mean/max/min across observed ranks at each aligned step; missing is not zero')
    if pipeline:
        result.update(alignment=alignment, selection=selection)
    result['statistics'] = aggregate_statistics(result)
    return result


def aggregate_statistics(overview):
    """Export the exact selected rank cohort used by the HTML table and lines."""
    def summarize(values):
        valid = [value for value in values if value is not None]
        return dict(count=len(valid), total=sum(valid) if valid else None,
                    mean=sum(valid)/len(valid) if valid else None,
                    max=max(valid) if valid else None, min=min(valid) if valid else None)
    index = {(s['rank_id'], s['step_id'], s['scope']): s['metrics'] for s in overview['samples']}
    groups = [g for g in overview['aligned_steps'] if not g['excluded_from_overview']]
    result = {}
    for scope in ('model', 'main', 'draft'):
        result[scope] = {}
        for metric in METRICS:
            trend = []
            totals = {rank: [] for rank in overview['rank_ids']}
            for group in groups:
                values = {rank: index.get((rank, group['rank_steps'].get(rank), scope), {}).get(metric)
                          for rank in overview['rank_ids']}
                trend.append(dict(step_id=group['step_id'], aligned_step_id=group.get('aligned_step_id'),
                                  rank_values=values, **summarize(values.values())))
                for rank, value in values.items():
                    totals[rank].append(value)
            rank_totals = {rank: sum(values) if values and all(v is not None for v in values) else None
                           for rank, values in totals.items()}
            result[scope][metric] = dict(table=summarize(rank_totals.values()), rank_totals=rank_totals, trend=trend)
    return result


def refresh_rank_overview(directory, reports, alignment, reference_rank):
    """Refresh the existing reference report and its HTML from explicit inputs."""
    from .workload_html import render_report
    directory = Path(directory)
    target = directory / 'report_data.json'
    data = json.loads(target.read_text(encoding='utf-8'))
    reference = reports[reference_rank]
    if (data['metadata']['trace_digest'] != reference['metadata']['trace_digest']
            or {s['step_id'] for s in data['steps']} != {s['step_id'] for s in reference['steps']}):
        raise ValueError('Reference report does not match the target report')
    data['rank_overview'] = build_rank_overview(reports, alignment, reference_rank)
    staged_data = directory / 'report_data.rank-overview.new.json'
    staged_html = directory / 'workload_report.rank-overview.new.html'
    if staged_data.exists() or staged_html.exists():
        raise ValueError('Rank overview staging files already exist')
    try:
        staged_data.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
        render_report(data, staged_html)
        staged_data.replace(target)
        staged_html.replace(directory / 'workload_report.html')
    finally:
        staged_data.unlink(missing_ok=True)
        staged_html.unlink(missing_ok=True)
    return data['rank_overview']


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True, help='Existing reference report directory to refresh')
    parser.add_argument('--rank-report', action='append', required=True, help='Physical rank identity=report_data.json; repeat for every rank')
    parser.add_argument('--reference-rank', required=True)
    parser.add_argument('--alignment', type=Path, required=True, help='JSON containing evidence and explicit groups')
    args = parser.parse_args()
    reports = {}
    try:
        for entry in args.rank_report:
            rank, path = entry.split('=', 1)
            if rank in reports:
                raise ValueError('Repeated physical rank identity')
            reports[rank] = json.loads(Path(path).read_text(encoding='utf-8'))
        result = refresh_rank_overview(args.report, reports, json.loads(args.alignment.read_text(encoding='utf-8')), args.reference_rank)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, str(error) + '\n')
    print(json.dumps(dict(rank_count=len(result['rank_ids']), aligned_step_count=len(result['aligned_steps']))))


if __name__ == '__main__':
    main()
