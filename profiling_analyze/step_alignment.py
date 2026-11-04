"""Cross-rank joins from DP AllReduce pairs, explicit IDs or reviewed mappings."""
import json
from collections import defaultdict
from itertools import combinations

from .attribution import bounds

SYNC_FUNCTIONS = ('_sync_metadata_across_dp', '_run_ar')


def _scalar(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return False
    if isinstance(value, int):
        return value >= 0
    value = value.strip()
    return bool(value) and not (value.startswith('-') and value[1:].isdigit())


def extract_step_records(events, model, timing, *, field_contract=None, offset_ns=0, sync_context=None):
    """Resolve Python parent IDs within a thread; never use temporal containment."""
    py_indices = defaultdict(list)
    sync_indices, controls = [], []
    for index, event in enumerate(events):
        args, name = event.get('args', {}), event.get('name', '')
        if event.get('cat') == 'python_function' and 'Python id' in args:
            py_indices[(event.get('pid'), event.get('tid'), args['Python id'])].append(index)
        if event.get('ph') != 'X':
            continue
        if any(name.endswith(': '+function) for function in SYNC_FUNCTIONS):
            sync_indices.append(index)
        if (name.endswith(': stop_profile') or
                (name.endswith(': stop') and ('profiler.py(' in name or '/profiler/wrapper.py(' in name))):
            controls.append(dict(source_event_id=f"{model['rank_id']}:event:{index}", name=name,
                                 start_ns=bounds(event)[0]+offset_ns, clock='host'))
    owners = {s['source_index']: s['cpu_step_id'] for s in model['steps']}
    sync_owners = {i:(sid, 'main') for i,sid in owners.items()}
    for s in model['steps']:
        if s.get('sample_event_id'):
            sync_owners[int(s['sample_event_id'].rsplit(':', 1)[1])] = (s['cpu_step_id'], 'draft')
    records = {s['step_id']: dict(step_id=s['step_id'], host_start_ns=int(s['execute_start_ns'])+offset_ns,
                  host_end_ns=int(s['execute_end_ns'])+offset_ns,
                  host_output_end_ns=(int(s['execute_start_ns'])+s['host_duration_ns']+offset_ns
                                      if s['host_duration_ns'] is not None else None),
                  source_event_id=s['source_event_id'], is_first=s['is_first'],
                  model_available=s['model_span_ns'] is not None, match_keys=[], anchors=[], association_issues=[])
               for s in timing['steps']}
    contract = field_contract or {}
    if contract and (contract.get('kind') not in ('global_step', 'collective') or not contract.get('namespace')
                     or not contract.get('description')):
        raise ValueError('Field contract needs kind, namespace and field semantics description')

    def key_for(event, source_id):
        args = event.get('args', {})
        fields = ([contract.get('field')] if contract.get('kind') == 'global_step'
                  else [contract.get('group_field'), contract.get('sequence_field')])
        if contract.get('epoch_field'):
            fields.insert(0, contract['epoch_field'])
        if not fields or not all(isinstance(field, str) and field for field in fields):
            raise ValueError('Missing alignment field names')
        values = [args.get(field) for field in fields]
        if not all(_scalar(value) for value in values):
            return None
        return dict(key=json.dumps([contract['namespace'], contract['kind'], values], ensure_ascii=False),
                    method=contract['kind']+'_fields', source_event_id=source_id, fields=dict(zip(fields, values)))

    if contract.get('kind') == 'global_step':
        for index, sid in owners.items():
            key = key_for(events[index], records[sid]['source_event_id'])
            if key:
                records[sid]['match_keys'].append(key)
    unresolved = []
    for index in sync_indices:
        event = events[index]
        cursor, visited, chain, owner = index, set(), [], None
        while cursor not in visited:
            visited.add(cursor)
            chain.append(f"{model['rank_id']}:event:{cursor}")
            if cursor in sync_owners:
                owner, role = sync_owners[cursor]
                break
            node = events[cursor]
            parents = py_indices.get((node.get('pid'), node.get('tid'), node.get('args', {}).get('Python parent id')), [])
            if len(parents) != 1:
                break
            cursor = parents[0]
        if owner is None:
            unresolved.append(dict(source_event_id=f"{model['rank_id']}:event:{index}", reason='missing_or_ambiguous_python_parent'))
            continue
        left, right = bounds(event)
        source_id = f"{model['rank_id']}:event:{index}"
        records[owner]['anchors'].append(dict(source_event_id=source_id, function=event['name'].rsplit(': ', 1)[-1],
                                             start_ns=left+offset_ns, end_ns=right+offset_ns, call_chain=chain, role=role))
        if contract.get('kind') == 'collective':
            key = key_for(event, source_id)
            if key:
                records[owner]['match_keys'].append(key)
    for record in records.values():
        record['anchors'].sort(key=lambda a: (a['start_ns'], a['source_event_id']))
    from .sync_alignment import extract_sync_pairs
    pairs, pair_unowned = extract_sync_pairs(events, model, py_indices, sync_context)
    for sid, record in records.items():
        record['sync_pair'] = pairs[sid]
    return dict(steps=list(records.values()), control_events=controls, unresolved_sync_calls=unresolved,
                synchronization_context=sync_context or {}, unowned_pair_sync_calls=pair_unowned)


def align_steps(rank_records, reference_rank, *, tolerance_ns=None, confirmed_mapping=None,
                timestamp_candidates=False):
    """Return reproducible joins, including missing and ambiguous groups.

    Main/draft AllReduce pairs require a verified DP source/parent chain and
    comparable host clocks, positive shared intervals, mutual uniqueness and
    monotonic rank-local ordering. Legacy endpoint-window matching is removed.
    Explicit keys and reviewed mappings remain compatible and are checked for
    duplicate rank membership and order inversions, without a time window.
    """
    if (reference_rank not in rank_records or type(timestamp_candidates) is not bool
            or (tolerance_ns is not None and (type(tolerance_ns) is not int or tolerance_ns < 0))):
        raise ValueError('Invalid reference rank or timestamp tolerance')
    if timestamp_candidates or tolerance_ns is not None:
        raise ValueError('Endpoint-window matching has been removed; use main/draft AllReduce interval pairs')
    nodes = {(rank, step['step_id']): step for rank, record in rank_records.items() for step in record['steps']}
    if len(nodes) != sum(len(r['steps']) for r in rank_records.values()):
        raise ValueError('Duplicate rank-local step')
    parent = {node: node for node in nodes}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def join(a, b):
        parent[root(b)] = root(a)

    keys = defaultdict(list)
    keyed = set()
    for node, step in nodes.items():
        for key in step['match_keys']:
            keys[key['key']].append(node)
            keyed.add(node)
    for members in keys.values():
        for member in members[1:]:
            join(members[0], member)
    reviewed = set()
    if confirmed_mapping is not None:
        mapping = confirmed_mapping
        if (mapping.get('schema_version') != 1 or not isinstance(mapping.get('description'), str)
                or not mapping['description'].strip() or not isinstance(mapping.get('source'), str)
                or not mapping['source'].strip() or not isinstance(mapping.get('groups'), list)
                or not mapping['groups']):
            raise ValueError('Reviewed mapping needs schema_version, source, description and explicit groups')
        for group in mapping['groups']:
            members = group.get('rank_steps', {})
            if not isinstance(members, dict) or set(members) != set(rank_records):
                raise ValueError('Reviewed group must include exactly the selected rank set')
            group_nodes = list(members.items())
            for node in group_nodes:
                if node not in nodes or node in reviewed:
                    raise ValueError('Unknown or reused rank-local step in reviewed mapping')
                reviewed.add(node)
                keyed.add(node)
            for node in group_nodes[1:]:
                join(group_nodes[0], node)
    components = defaultdict(list)
    for node in keyed:
        components[root(node)].append(node)
    groups, used = [], set()

    def make_group(members, status, method, reasons=()):
        members = sorted(members)
        used.update(members)
        duplicate = len({rank for rank, _ in members}) != len(members)
        return dict(status='conflict' if duplicate else status, match_method=method,
                    reasons=list(reasons)+(['duplicate_rank_membership'] if duplicate else []),
                    rank_steps={} if duplicate else dict(members),
                    members=[dict(rank_id=r, step_id=s, source_event_id=nodes[(r, s)]['source_event_id'],
                                  match_keys=nodes[(r, s)]['match_keys'], anchors=nodes[(r, s)]['anchors'],
                                  sync_pair=nodes[(r, s)].get('sync_pair')) for r, s in members])

    for members in components.values():
        method = 'reviewed_mapping' if any(node in reviewed for node in members) else 'explicit_fields'
        groups.append(make_group(members, 'confirmed', method))
    from .sync_alignment import match_sync_pairs
    unkeyed = {node:step for node,step in nodes.items() if node not in used}
    synchronized, diagnostics = match_sync_pairs(unkeyed, rank_records)
    for match in synchronized:
        group = make_group(match['members'], 'confirmed', 'sync_all_reduce_intervals')
        group['sync_interval_evidence'] = match['evidence']
        groups.append(group)
    for node in sorted(unkeyed, key=lambda n:(nodes[n]['host_start_ns'], n)):
        if node in used: continue
        status, reasons = diagnostics.get(node, ('unmatched', ['missing_sync_pair_evidence']))
        groups.append(make_group([node], status, 'none', reasons))
    # A common identifier must also preserve execution order in every rank pair.
    for ra, rb in combinations(sorted(rank_records), 2):
        both = [g for g in groups if ra in g['rank_steps'] and rb in g['rank_steps']]
        both.sort(key=lambda g: nodes[(ra, g['rank_steps'][ra])]['host_start_ns'])
        for i, current in enumerate(both):
            for previous in both[:i]:
                if nodes[(rb, previous['rank_steps'][rb])]['host_start_ns'] >= nodes[(rb, current['rank_steps'][rb])]['host_start_ns']:
                    for group in (previous, current):
                        group['status'] = 'conflict'
                        if 'nonmonotonic_mapping' not in group['reasons']:
                            group['reasons'].append('nonmonotonic_mapping')
    groups.sort(key=lambda g: (min(nodes[(m['rank_id'], m['step_id'])]['host_start_ns'] for m in g['members']),
                               tuple((m['rank_id'], m['step_id']) for m in g['members'])))
    for i, group in enumerate(groups):
        group['aligned_step_id'] = f'aligned:{i:06d}'
        group['reference_step_id'] = group['rank_steps'].get(reference_rank)
    result = dict(schema_version=1, reference_rank=reference_rank, rank_ids=sorted(rank_records), groups=groups,
                timestamp_tolerance_ns=None, timestamp_policy='paired_all_reduce_interval_overlap',
                alignment_rules_version=2,
                status_counts={status: sum(g['status'] == status for g in groups)
                               for status in ('confirmed', 'inferred', 'ambiguous', 'conflict', 'unmatched')})
    if confirmed_mapping is not None:
        result['mapping_confirmation'] = {k: v for k, v in confirmed_mapping.items() if k != 'groups'}
        result['mapping_confirmation']['group_count'] = len(confirmed_mapping['groups'])
    return result
