"""Source-backed DP synchronization pairs and cross-rank interval matching."""
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from .attribution import bounds


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def synchronization_contexts(manifest):
    """Identify a common DP group and comparable HOST clocks from export evidence.

    Same-host exports are mapped from wall time to the shared host monotonic
    clock using profiler_info anchors. This never calibrates an NPU clock.
    An explicit validated clock_mapping supports other deployments.
    """
    ranks = manifest['ranks']
    contexts = {r['rank_id']: dict(status='unavailable', reason='missing_dp_group_or_host_clock_evidence') for r in ranks}
    captures, groups, source_files = {}, {}, {}
    for item in ranks:
        rank, profile = item['rank_id'], Path(item['profile'])
        infos = list(profile.parent.glob('profiler_info_*.json'))
        meta = profile.parent / 'profiler_metadata.json'
        if len(infos) != 1 or not meta.is_file(): return contexts
        capture = _read(infos[0])
        if str(capture.get('rank_id')) != rank: return contexts
        dp = [g for g in _read(meta).get('parallel_group_info', {}).values() if g.get('group_name') == 'dp']
        if len(dp) != 1: return contexts
        members = dp[0].get('global_ranks', [])
        position = dp[0].get('group_rank')
        if (not members or any(type(x) is not int for x in members) or len(set(members)) != len(members)
                or type(position) is not int or not 0 <= position < len(members) or str(members[position]) != rank):
            return contexts
        groups[rank] = tuple(members)
        captures[rank] = capture
        source_files[rank] = [dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                              for p in (infos[0], meta)]
    if len(set(groups.values())) != 1 or not set(contexts) <= {str(r) for r in next(iter(groups.values()))}:
        return contexts
    clock = manifest.get('clock_mapping') or {}
    if clock.get('status') == 'validated' and clock.get('domain') and clock.get('description'):
        for item in ranks:
            rank = item['rank_id']
            contexts[rank] = dict(status='available', dp_global_ranks=list(groups[rank]),
                                  clock_domain=clock['domain'], clock_offset_ns=item.get('clock_offset_ns', 0),
                                  clock_basis='explicit_validated_host_clock_mapping', clock_evidence=clock,
                                  source_files=source_files[rank])
        return contexts
    # Scope host identity to one cluster export; a hostname alone is not identity.
    cluster_paths = {(Path(r['profile']).parent.parent / 'cluster_analysis_output/cluster_analysis.db').resolve() for r in ranks}
    if len(cluster_paths) != 1: return contexts
    cluster = next(iter(cluster_paths))
    if not cluster.is_file() or any(item.get('clock_offset_ns', 0) for item in ranks): return contexts
    wal = Path(str(cluster)+'-wal')
    if wal.exists() and wal.stat().st_size:
        return {rank:dict(status='unavailable', reason='cluster_host_metadata_has_uncheckpointed_wal') for rank in contexts}
    before = hashlib.sha256(cluster.read_bytes()).hexdigest()
    try:
        with closing(sqlite3.connect(cluster.as_uri() + '?mode=ro&immutable=1', uri=True)) as connection:
            mapping = connection.execute('SELECT rankId,deviceId,hostUid,profilePath FROM RankDeviceMap').fetchall()
            hosts = connection.execute('SELECT hostUid,hostName FROM HostInfo').fetchall()
    except sqlite3.DatabaseError:
        return contexts
    if hashlib.sha256(cluster.read_bytes()).hexdigest() != before:
        raise ValueError('Cluster host metadata changed during synchronization-clock inspection')
    selected = {}
    for item in ranks:
        rank = item['rank_id']
        rows = [row for row in mapping if str(row[0]) == rank]
        if len(rows) != 1: return contexts
        row = rows[0]
        if str(row[3]).replace('\\', '/').rstrip('/').rsplit('/', 1)[-1] != Path(item['profile']).parent.name:
            return contexts
        selected[rank] = row
    host_ids = {str(row[2]) for row in selected.values()}
    if len(host_ids) != 1: return contexts
    host_id = next(iter(host_ids))
    host_rows = [row for row in hosts if str(row[0]) == host_id]
    if not host_id or len(host_rows) != 1: return contexts
    offsets = {}
    for rank, capture in captures.items():
        end = capture.get('end_info', {})
        wall, mono = end.get('collectionTimeEnd'), end.get('MonotonicTimeEnd')
        if type(wall) is not int or type(mono) is not int or min(wall, mono) <= 0: return contexts
        offsets[rank] = mono - wall
    for rank in contexts:
        contexts[rank] = dict(status='available', dp_global_ranks=list(groups[rank]),
                              clock_domain=f'cluster:{before}:host:{host_id}:monotonic',
                              clock_offset_ns=offsets[rank], clock_basis='exporter_same_host_monotonic',
                              source_files=source_files[rank]+[dict(path=str(cluster), sha256=before)],
                              clock_evidence=dict(cluster_path=str(cluster), cluster_sha256=before,
                                                  host_uid=host_id, host_name=host_rows[0][1],
                                                  wall_end_ns=captures[rank]['end_info']['collectionTimeEnd'],
                                                  monotonic_end_ns=captures[rank]['end_info']['MonotonicTimeEnd']),
                              scope='host synchronization identity only; NPU clocks remain uncalibrated')
    return contexts


def extract_sync_pairs(events, model, py_indices, context=None):
    """Attach exact main/draft sync -> all_reduce -> wait parent-chain evidence."""
    context = context or dict(status='unavailable', reason='missing_dp_group_or_host_clock_evidence')
    prefix = model['rank_id']
    eid = lambda i: f'{prefix}:event:{i}'
    owners, source_issues = {}, {}
    sources = model.get('runtime_evidence', {}).get('sources', {})
    reviewed = all(sources.get(k, {}).get('status') == 'reviewed_source_match' for k in ('runner', 'proposer'))
    for s in model['steps']:
        sid = s['cpu_step_id']
        owners[s['source_index']] = (sid, 'main')
        issues = []
        if not reviewed: issues.append('runtime_dp_sync_source_unverified')
        if (s.get('execution_contract') != 'source_confirmed_trace_matched'
                or s.get('sample_association') != 'source_state_machine_inferred'):
            issues.append('execute_sample_state_unverified')
        if s.get('sample_event_id'):
            owners[int(s['sample_event_id'].rsplit(':', 1)[1])] = (sid, 'draft')
        source_issues[sid] = issues

    cache = {}
    def ancestors(index):
        if index in cache: return cache[index]
        cursor, seen, chain = index, set(), []
        while cursor not in seen:
            seen.add(cursor); chain.append(cursor)
            e = events[cursor]
            parents = py_indices.get((e.get('pid'), e.get('tid'), e.get('args', {}).get('Python parent id')), [])
            if len(parents) != 1: break
            parent = parents[0]
            a, b = bounds(e); c, d = bounds(events[parent])
            if not c <= a <= b <= d: break
            cursor = parent
        cache[index] = chain
        return chain

    sync, reductions, waits = [], [], []
    for i, e in enumerate(events):
        if e.get('ph') != 'X' or e.get('cat') != 'python_function': continue
        name = e.get('name', '')
        if 'model_runner_v1.py(' in name and name.endswith(': _sync_metadata_across_dp'): sync.append(i)
        if 'distributed_c10d.py(' in name and name.endswith(': all_reduce'): reductions.append(i)
        if name.startswith('<built-in method wait of '): waits.append(i)
    sync_set, reduction_set = set(sync), set(reductions)
    reductions_by_sync, waits_by_reduce = defaultdict(list), defaultdict(list)
    for i in reductions:
        parent = next((p for p in ancestors(i) if p in sync_set), None)
        if parent is not None: reductions_by_sync[parent].append(i)
    for i in waits:
        parent = next((p for p in ancestors(i) if p in reduction_set), None)
        if parent is not None: waits_by_reduce[parent].append(i)
    calls = defaultdict(lambda: defaultdict(list))
    unowned = []
    for i in sync:
        chain = ancestors(i)
        owner = next((owners[p] for p in chain if p in owners), None)
        if owner is None:
            unowned.append(dict(source_event_id=eid(i), reason='sync_without_execute_or_sample_parent'))
            continue
        sid, role = owner
        row = dict(sync_event_id=eid(i), sync_start_ns=bounds(events[i])[0], sync_end_ns=bounds(events[i])[1],
                   parent_chain=[eid(p) for p in chain], parent_functions=[events[p].get('name','') for p in chain],
                   host_pid=events[i].get('pid'), host_tid=events[i].get('tid'),
                   recorded_is_draft_model=events[i].get('args',{}).get('is_draft_model'), all_reduce_calls=[])
        for ar in reductions_by_sync[i]:
            a, b = bounds(events[ar])
            row['all_reduce_calls'].append(dict(source_event_id=eid(ar), raw_start_ns=a, raw_end_ns=b,
                start_ns=a+context.get('clock_offset_ns', 0), end_ns=b+context.get('clock_offset_ns', 0),
                parent_chain=[eid(p) for p in ancestors(ar)],
                waits=[dict(source_event_id=eid(w), start_ns=bounds(events[w])[0], end_ns=bounds(events[w])[1],
                            parent_chain=[eid(p) for p in ancestors(w)]) for w in waits_by_reduce[ar]]))
        calls[sid][role].append(row)
    pairs = {}
    for s in model['steps']:
        sid = s['cpu_step_id']; issues = list(source_issues[sid]); roles = {}
        for role in ('main', 'draft'):
            entries = calls[sid][role]
            if len(entries) != 1:
                issues.append(f'{role}_sync_count:{len(entries)}'); continue
            row = entries[0]; roles[role] = row
            if len(row['all_reduce_calls']) != 1:
                issues.append(f'{role}_allreduce_count:{len(row["all_reduce_calls"])}'); continue
            ar = row['all_reduce_calls'][0]
            if ar['end_ns'] <= ar['start_ns']: issues.append(f'{role}_empty_allreduce_interval')
            if len(ar['waits']) != 1: issues.append(f'{role}_blocking_wait_count:{len(ar["waits"])}')
        if len(roles) == 2 and roles['main']['sync_end_ns'] > roles['draft']['sync_start_ns']:
            issues.append('main_draft_sync_order_invalid')
        local_issues = list(issues)
        if context.get('status') != 'available': issues.append(context.get('reason', 'host_clock_or_dp_group_unverified'))
        pairs[sid] = dict(status='available' if not issues else 'unavailable', issues=issues,
                          local_status='available' if not local_issues else 'unavailable', local_issues=local_issues,
                          call_counts={role:len(calls[sid][role]) for role in ('main','draft')},
                          clock_domain=context.get('clock_domain'), dp_global_ranks=context.get('dp_global_ranks'),
                          clock_basis=context.get('clock_basis'), roles=roles,
                          identity_quality='source_and_parent_chain_inferred')
    return pairs, unowned


def match_sync_pairs(nodes, rank_ids):
    """Require complete, mutually unique rank sets and positive overlaps in BOTH roles."""
    expected = set(rank_ids)
    pairs = {node:s.get('sync_pair', {}) for node,s in nodes.items()}
    eligible = {node:p for node,p in pairs.items() if p.get('status') == 'available'}
    def window(p, role):
        ar = p['roles'][role]['all_reduce_calls'][0]
        return ar['start_ns'], ar['end_ns']
    def compatible(a, b):
        pa, pb = eligible[a], eligible[b]
        return (a[0] != b[0] and pa.get('clock_domain') and pa['clock_domain'] == pb.get('clock_domain')
                and pa.get('dp_global_ranks') and pa['dp_global_ranks'] == pb.get('dp_global_ranks')
                and all(max(window(pa,r)[0], window(pb,r)[0]) < min(window(pa,r)[1],window(pb,r)[1])
                        for r in ('main','draft')))
    adjacent = {node:defaultdict(list) for node in eligible}
    ordered = sorted(eligible)
    for i, a in enumerate(ordered):
        for b in ordered[i+1:]:
            if compatible(a,b):
                adjacent[a][b[0]].append(b); adjacent[b][a[0]].append(a)
    groups, diagnostics, used = [], {}, set()
    for node in sorted(nodes, key=lambda n:(nodes[n]['host_start_ns'], n)):
        if node in used: continue
        if node not in eligible:
            diagnostics[node] = ('unmatched', pairs[node].get('issues') or ['missing_sync_pair_evidence']); continue
        choices = adjacent[node]
        if any(len(v)>1 for v in choices.values()):
            diagnostics[node] = ('ambiguous', ['multiple_sync_interval_matches']); continue
        if set(choices) != expected-{node[0]}:
            diagnostics[node] = ('unmatched', ['missing_peer_sync_pair']); continue
        members = sorted([node]+[v[0] for v in choices.values()])
        if (any(m in used for m in members) or
                not all(adjacent[a].get(b[0],[]) == [b] for a in members for b in members if a != b)):
            diagnostics[node] = ('ambiguous', ['nonunique_or_nonmutual_sync_match']); continue
        overlap = {r:dict(start_ns=max(window(eligible[m],r)[0] for m in members),
                               end_ns=min(window(eligible[m],r)[1] for m in members)) for r in ('main','draft')}
        if not all(v['end_ns']>v['start_ns'] for v in overlap.values()):
            diagnostics[node] = ('unmatched', ['no_common_allreduce_interval']); continue
        groups.append(dict(members=members, evidence=dict(clock_domain=eligible[node]['clock_domain'],
                      dp_global_ranks=eligible[node]['dp_global_ranks'], common_allreduce_intervals=overlap,
                      identity_quality='source_and_sync_interval_inferred',
                      validation='two roles; complete selected rank set; mutual uniqueness; order checked by align_steps')))
        used.update(members)
    return groups, diagnostics
