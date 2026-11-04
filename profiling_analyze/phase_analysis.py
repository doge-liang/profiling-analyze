"""Reviewed host call paths and device-flow phase views; never reassign members."""
from collections import defaultdict
from pathlib import Path
import re

from .attribution import bounds, union

ACTIVE_TASKS = frozenset(('AI_CORE', 'AI_VECTOR_CORE', 'MIX_AIC', 'MIX_AIV',
                         'AI_CPU', 'MEMCPY_ASYNC', 'HCCL'))
CONTROL_TASKS = frozenset(('DAVID_EVENT_RECORD', 'DAVID_EVENT_WAIT', 'DAVID_EVENT_RESET',
                          'EVENT_RECORD', 'EVENT_WAIT', 'EVENT_RESET', 'MODEL_EXECUTE',
                          'NOTIFY_WAIT', 'NOTIFY_RECORD',
                          # CANN 9.2 exported control labels (kept verbatim).
                          'EVENT RECORD', 'EVENT WAIT', 'NOTIFY RECORD',
                          'NOTIFY WAIT', 'MODEL_WAIT_COMPLETE'))
CALLS = (('runner', 'model_runner_v1.py', '_prepare_inputs', 'input_prepare'),
         ('runner', 'model_runner_v1.py', '_build_attention_metadata', 'input_prepare'),
         ('runner', 'model_runner_v1.py', '_sample', 'sampling_verify'),
         ('proposer', 'llm_base_proposer.py', 'prepare_inputs_padded', 'input_prepare'))
# These extend NPU views only; existing Host input-preparation measurements retain
# their original scope. Model work outside forward markers keeps its Step owner.
NPU_CALLS = (
    ('layer', 'models/deepseek_v4/model.py', 'compute_logits', 'target'),
    *[('dspark', 'models/deepseek_v4/dspark.py', name, 'draft') for name in
      ('compute_logits', 'markov_embed', 'markov_bias', 'combine_hidden_states', 'precompute_and_store_context_kv')],
    *[('proposer', 'llm_base_proposer.py', name, 'input_prepare') for name in
      ('build_draft_attn_metadata', 'prepare_next_token_ids_padded', '_prepare_inputs_outside_draft_runnable')],
    ('proposer', 'llm_base_proposer.py', '_sample_draft_from_logits', 'sampling_verify'),
    *[('runner', 'model_runner_v1.py', name, 'input_prepare') for name in
      ('_sanitize_placeholder_input_ids_for_forward', '_pad_query_start_loc_for_fia')],
    ('output', 'gpu_model_runner.py', '_get_positions', 'input_prepare'),
)
SUBMIT = re.compile(r'AscendCL@(?:aclnn\w*|aclrtLaunchKernel\w*|aclrtMemcpyAsync|aclrtMemsetAsync|aclmdl(?:RI)?ExecuteAsync)$')


def task_kind(row):
    kind = str(row['raw'].get('args', {}).get('Task Type', ''))
    # CANN exports copies as name=MEMCPY_ASYNC, Type=UBDMA/SDMA_SQE in trace,
    # and kernel_type=MEMCPY_ASYNC in task_time.csv. Other DMA types stay unknown.
    return 'MEMCPY_ASYNC' if kind in ('UBDMA', 'SDMA_SQE') and row.get('name') == 'MEMCPY_ASYNC' else kind


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError('Negative interval')
        if a == b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def subtract(intervals, cuts):
    cuts = merge(cuts)
    result = []
    for a, b in merge(intervals):
        cursor = a
        for left, right in cuts:
            if right <= cursor:
                continue
            if left >= b:
                break
            if cursor < left:
                result.append([cursor, left])
            cursor = max(cursor, right)
        if cursor < b:
            result.append([cursor, b])
    return result


def build_phases(events, model, rows, dispatch):
    from .supplementary import file_info
    runtime = model.get('runtime_evidence', {})
    sources, verified = [], set()
    for key in ('runner', 'proposer', 'output', 'layer', 'dspark'):
        s = runtime.get('sources', {}).get(key, {})
        path = Path(s.get('path', ''))
        if s.get('status') == 'reviewed_source_match' and path.is_file():
            actual = file_info(path)
            if actual['sha256'] == s.get('sha256'):
                verified.add(key)
                sources.append(actual)
    audit = dict(schema_version=1, classification_version=2, sources=sources, calls=[], issues=[], unclassified_events=[],
                 policy='Reviewed Python parent paths and unique device flows; canonical membership unchanged. Host times are thread unions, NPU times are device unions.')
    if 'runner' not in verified:
        audit['issues'].append(dict(reason='reviewed_runner_source_required'))
        return list(dispatch), audit
    py, candidates, apis = defaultdict(list), [], []
    for i, event in enumerate(events):
        args, name = event.get('args', {}), event.get('name', '').replace('\\', '/')
        if event.get('cat') == 'python_function' and 'Python id' in args:
            py[event.get('pid'), event.get('tid'), str(args['Python id'])].append(i)
            for key, file, func, stage in (*CALLS, *NPU_CALLS):
                if key in verified and '/' + file + '(' in name and name.endswith(': ' + func):
                    candidates.append((i, stage, key, (key, file, func, stage) in NPU_CALLS, 'reviewed_function'))
            if {'proposer', 'dspark'} <= verified and name.startswith('<built-in method argmax of Tensor object'):
                candidates.append((i, 'sampling_verify', 'proposer', True, 'draft_inline_argmax'))
        if event.get('ph') == 'X' and SUBMIT.fullmatch(name) and not name.endswith('GetWorkspaceSize'):
            apis.append(i)
    roots = {s['source_index']: s['cpu_step_id'] for s in model['steps']}
    for s in model['steps']:
        if s.get('sample_event_id') and s.get('sample_chain_id'):
            roots[int(s['sample_event_id'].rsplit(':', 1)[1])] = s['cpu_step_id']

    def parent_path(index):
        chain, seen = [], set()
        while index not in seen:
            seen.add(index)
            chain.append(index)
            if index in roots:
                return chain, roots[index]
            e = events[index]
            matches = py.get((e.get('pid'), e.get('tid'), str(e.get('args', {}).get('Python parent id'))), [])
            if len(matches) != 1:
                break
            parent = matches[0]
            a, b = bounds(events[parent]); c, d = bounds(e)
            if not a <= c <= d <= b:
                break
            index = parent
        return chain, None

    calls_by_thread = defaultdict(list)
    for i, stage, source_key, npu_only, rule in candidates:
        path, sid = parent_path(i)
        if rule == 'draft_inline_argmax':
            if not any('/llm_base_proposer.py(' in events[j].get('name', '').replace('\\', '/')
                       and events[j].get('name', '').endswith(': _run_merged_draft') for j in path):
                continue
        if sid is None:
            audit['issues'].append(dict(source_event_id=f"{model['rank_id']}:event:{i}", reason='phase_parent_path_unresolved'))
            continue
        e = events[i]; a, b = bounds(e)
        row = dict(step_id=sid, stage=stage, source_event_id=f"{model['rank_id']}:event:{i}",
                   start_ns=a, end_ns=b, pid=e['pid'], tid=e['tid'], name=e['name'],
                   npu_only=npu_only, rule=rule, source_key=source_key,
                   model_role=('draft' if source_key in ('proposer', 'dspark') else 'target'),
                   parent_chain=[f"{model['rank_id']}:event:{j}" for j in path])
        audit['calls'].append(row)
        calls_by_thread[e['pid'], e['tid']].append(row)

    # Submission APIs can use a pseudo-process, but Thread Id must resolve uniquely.
    host_pids = defaultdict(set)
    for pid, tid, _ in py:
        host_pids[str(tid)].add(pid)
    submission_by_thread = defaultdict(list)
    for i in apis:
        e = events[i]; tid = e.get('args', {}).get('Thread Id', e.get('tid'))
        pids = host_pids[str(tid)]
        if len(pids) == 1 and str(tid) == str(e.get('tid')):
            submission_by_thread[next(iter(pids)), e['tid']].append(bounds(e))
    samples = list(dispatch)
    host_groups = defaultdict(list)
    for call in audit['calls']:
        if call['stage'] == 'input_prepare' and not call['npu_only']:
            host_groups[call['step_id'], call['pid'], call['tid']].append(call)
    host_samples = defaultdict(list)
    for (sid, pid, tid), calls in host_groups.items():
        original = [(c['start_ns'], c['end_ns']) for c in calls]
        exclusive = subtract(original, submission_by_thread[pid, tid])
        host_samples[sid].append((pid, tid, calls, exclusive, union(original)))
    for sid, groups in host_samples.items():
        samples.append(dict(step_id=sid, side='host', stage='input_prepare', status='partial',
            duration_ns=sum(union(g[3]) for g in groups),
            inclusive_duration_ns=sum(g[4] for g in groups),
            intervals=[dict(start_ns=a, end_ns=b, pid=pid, tid=tid) for pid, tid, _, ints, _ in groups for a, b in ints],
            source_event_ids=[c['source_event_id'] for _, _, calls, _, _ in groups for c in calls],
            reason='已核验输入准备调用的线程内区间并集，扣除同线程提交 API；仅覆盖已识别调用。'))
    chains = {c['chain_id']: c for c in model.get('association_chains', [])}
    if 'output' in verified:
        for s in model['steps']:
            chain = chains.get(s.get('output_chain_id'), {})
            if chain.get('kind') != 'output_event_object' or chain.get('cpu_step_ids') != [s['cpu_step_id']]:
                continue
            ids = chain.get('source_indices', [])
            if len(ids) != 5 or s.get('output_event_id') != f"{model['rank_id']}:event:{ids[-1]}":
                continue
            e, wait = events[ids[-1]], events[ids[-2]]
            a, b = bounds(e); c, d = bounds(wait)
            if not a <= c <= d <= b or (e.get('pid'), e.get('tid')) != (wait.get('pid'), wait.get('tid')):
                continue
            samples.append(dict(step_id=s['cpu_step_id'], side='host', stage='output_return', status='partial',
                duration_ns=b-a, wait_ns=d-c, processing_ns=(b-a)-(d-c),
                intervals=[dict(start_ns=a, end_ns=b, pid=e['pid'], tid=e['tid'], source_event_id=s['output_event_id'])],
                source_event_ids=chain['source_event_ids'],
                reason='已关联 get_output 调用，含结果就绪等待及整理；不含网络发送和 Detokenizer。'))

    by_index = {r['source_index']: r for r in rows}
    device_phases = defaultdict(set)
    device_evidence = defaultdict(list)
    device_roles = defaultdict(set)
    for link in model.get('flow_links', []):
        row = by_index.get(link['device_index'])
        if not row or not row['owner']:
            continue
        source = events[link['source_index']]; a, b = bounds(source)
        matches = [call for call in calls_by_thread[source.get('pid'), source.get('tid')]
                   if call['step_id'] == row['owner'] and call['start_ns'] <= a < call['end_ns'] and b <= call['end_ns']]
        # Only an evidenced Python child may override its enclosing phase. An
        # unrelated, overlapping call remains a conflict instead of "shortest wins".
        leaves = [call for call in matches if not any(call['source_event_id'] in other['parent_chain'][1:] for other in matches)]
        for call in leaves:
            device_phases[row['source_index']].add(call['stage'])
            device_roles[row['source_index']].add(call['model_role'])
            device_evidence[row['source_index']].append(dict(call_event_id=call['source_event_id'],
                flow_source_event_id=link['source_event_id'], stage=call['stage'], model_role=call['model_role'], rule=call['rule']))
    groups, excluded = defaultdict(list), defaultdict(int)
    resolved_roles = {}

    def exclude(row, reason):
        excluded[reason] += 1
        if task_kind(row) in ACTIVE_TASKS:
            audit['unclassified_events'].append(dict(source_event_id=row['source_event_id'],
                step_id=row['owner'], reason=reason, candidate_stages=sorted(device_phases[row['source_index']]),
                flow_evidence=device_evidence[row['source_index']]))

    for row in rows:
        task = task_kind(row)
        if not row['owner'] or task not in ACTIVE_TASKS:
            exclude(row, 'unowned_or_nonactive_task')
            continue
        phases = device_phases[row['source_index']]
        roles = device_roles[row['source_index']]
        if len(phases) > 1 or len(roles) > 1:
            exclude(row, 'phase_conflict')
            continue
        if phases:
            stage = next(iter(phases))
            role = next(iter(roles))
            canonical_role = {'main': 'target', 'draft': 'draft'}.get(row['scope'])
            if row['role_verified'] and canonical_role and role != canonical_role:
                exclude(row, 'phase_and_model_membership_conflict')
                continue
        elif row['role_verified'] and row['scope'] in ('main', 'draft'):
            stage = 'target' if row['scope'] == 'main' else 'draft'
            role = stage
        else:
            exclude(row, 'unclassified_active_task')
            continue
        resolved_roles[row['source_index']] = role
        groups[row['owner'], stage].append(row)
    for (sid, stage), members in groups.items():
        clocks = {r['clock_id'] for r in members}
        if len(clocks) != 1 or None in clocks:
            excluded['multiple_device_clocks'] += len(members)
            continue
        samples.append(dict(step_id=sid, side='npu', stage=stage, status='partial',
            duration_ns=union((r['start_ns'], r['end_ns']) for r in members), clock_id=next(iter(clocks)),
            intervals=[dict(start_ns=r['start_ns'], end_ns=r['end_ns'], stream_id=r['stream_id'],
                            model_role=resolved_roles[r['source_index']],
                            source_event_id=r['source_event_id'], flow_evidence=device_evidence[r['source_index']]) for r in members],
            reason='已核验阶段成员的设备活动区间并集；保留并发，不包含任务之间的间隙。'))
    audit['excluded_counts'] = dict(excluded)
    audit['sample_count'] = len(samples)
    return samples, audit
