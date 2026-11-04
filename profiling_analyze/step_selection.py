"""Select a common rank/step cohort without deleting or reassigning events."""


def select_steps(alignment, rank_records, *, common_stop_ns=None, clock_validated=False,
                 include_collection_teardown_steps=None):
    if common_stop_ns is not None and (type(common_stop_ns) is not int or not clock_validated):
        raise ValueError('A common cutoff requires validated clock mapping and integer nanoseconds')
    expected = set(alignment['rank_ids'])
    if expected != set(rank_records):
        raise ValueError('Selection rank set differs from alignment')
    overrides = [] if include_collection_teardown_steps is None else include_collection_teardown_steps
    if (not isinstance(overrides, list) or any(not isinstance(s, str) or not s for s in overrides)
            or len(set(overrides)) != len(overrides)):
        raise ValueError('include_collection_teardown_steps must be a list of unique reference step IDs')
    known = {g['reference_step_id'] for g in alignment['groups'] if g['reference_step_id'] is not None}
    if set(overrides) - known:
        raise ValueError('Unknown reference step ID in include_collection_teardown_steps')
    lookup = {(rank, step['step_id']): step for rank, record in rank_records.items() for step in record['steps']}
    cutoffs = {rank: min((e['start_ns'] for e in record['control_events']), default=None)
               for rank, record in rank_records.items()}
    if clock_validated:
        starts = [n for n in cutoffs.values() if n is not None]
        if common_stop_ns is not None:
            starts.append(common_stop_ns)
        if starts:
            common_stop_ns = min(starts)
            cutoffs = {rank: common_stop_ns for rank in rank_records}
    rows = []
    for group in alignment['groups']:
        reasons = []
        if group['status'] != 'confirmed':
            reasons.append('alignment_'+group['status'])
        if set(group['rank_steps']) != expected:
            reasons.append('missing_rank')
        if group['status'] == 'conflict':
            reasons.extend(group['reasons'])
        for member in group['members']:
            rank, sid = member['rank_id'], member['step_id']
            step = lookup[(rank, sid)]
            if step['is_first']:
                reasons.append('first_step:'+rank)
            if not step['model_available']:
                reasons.append('missing_model_members:'+rank)
            end = step['host_output_end_ns']
            if end is None:
                reasons.append('missing_output_boundary:'+rank)
                end = step['host_end_ns']
            if cutoffs[rank] is not None and max(end, step['host_end_ns']) >= cutoffs[rank]:
                reasons.append('collection_teardown:'+rank)
        waived = []
        if group['reference_step_id'] in overrides:
            waived = [r for r in reasons if r.startswith('collection_teardown:')]
            reasons = [r for r in reasons if not r.startswith('collection_teardown:')]
        rows.append(dict(aligned_step_id=group['aligned_step_id'], reference_step_id=group['reference_step_id'],
                         rank_steps=group['rank_steps'], alignment_status=group['status'],
                         included=not reasons, exclusion_reasons=sorted(set(reasons)),
                         waived_exclusion_reasons=sorted(set(waived))))
    selected = [row['aligned_step_id'] for row in rows if row['included']]
    return dict(schema_version=1, rank_ids=alignment['rank_ids'], rows=rows, selected_aligned_step_ids=selected,
                selected_step_count=len(selected), excluded_step_count=len(rows)-len(selected),
                stop_cutoffs_ns=cutoffs, clock_validated=clock_validated,
                include_collection_teardown_steps=overrides,
                measurement_scope='observed_canonical_model_members',
                policy='all selected ranks; confirmed one-to-one mapping; exclude FIRST and missing boundaries; exclude collection teardown except explicitly listed reference steps; retain slow steps')
