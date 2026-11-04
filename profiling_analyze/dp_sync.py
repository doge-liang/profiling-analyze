"""Host DP metadata anchors. Device boundaries always retain canonical membership."""
from collections import defaultdict
from copy import deepcopy
from .attribution import union


def project_sync_pairs(pairs, rank_id, *, saved_evidence=False):
    anchors, summaries = [], []
    observed = dict(main=0, draft=0)
    for sid, pair in pairs.items():
        issues = list(pair.get('local_issues', pair.get('issues', [])))
        available = pair.get('local_status', pair.get('status')) == 'available'
        roles = pair.get('roles', {})
        for role in ('main','draft'):
            observed[role] += pair.get('call_counts',{}).get(role, int(role in roles))
        if set(roles) != {'main','draft'}:
            available = False
            issues.append('incomplete_sync_pair')
        for role, row in roles.items():
            names = row.get('parent_functions', [])
            functions = [name.rsplit(': ',1)[-1] for name in names]
            if names:
                if role == 'main' and ('execute_model' not in functions or 'sample_tokens' in functions):
                    available=False;issues.append('target_execute_path_unverified')
                if role == 'draft' and not ('sample_tokens' in functions and 'propose_draft_token_ids' in functions
                        and any('proposer.py(' in name.replace('\\','/') for name in names)):
                    available=False;issues.append('draft_proposer_path_unverified')
            elif not saved_evidence:
                available=False;issues.append('sync_parent_function_names_missing')
            flag=row.get('recorded_is_draft_model')
            if flag is not None and (type(flag) is not bool or flag != (role=='draft')):
                available=False;issues.append('recorded_draft_flag_conflicts_with_parent_path')
            start,end=row.get('sync_start_ns'),row.get('sync_end_ns')
            if type(start) is not int or type(end) is not int or end<=start:
                available=False;issues.append('invalid_sync_bounds')
            reductions=row.get('all_reduce_calls',[])
            if len(reductions)!=1:
                available=False;issues.append('nonunique_allreduce')
            for reduction in reductions:
                a,b=reduction.get('raw_start_ns'),reduction.get('raw_end_ns')
                if any(type(x) is not int for x in (start,end,a,b)) or not start<=a<b<=end:
                    available=False;issues.append('allreduce_outside_sync')
                for wait in reduction.get('waits',[]):
                    c,d=wait.get('start_ns'),wait.get('end_ns')
                    if any(type(x) is not int for x in (a,b,c,d)) or not a<=c<=d<=b:
                        available=False;issues.append('wait_outside_allreduce')
        if len(roles)==2:
            main,draft=roles['main'],roles['draft']
            if all(type(r.get(k)) is int for r,k in ((main,'sync_end_ns'),(draft,'sync_start_ns'))):
                if main['sync_end_ns']>draft['sync_start_ns']:
                    available=False;issues.append('sync_order_conflict')
            if (main.get('host_pid'),main.get('host_tid')) != (draft.get('host_pid'),draft.get('host_tid')):
                available=False;issues.append('sync_host_thread_conflict')
        summaries.append(dict(step_id=sid,status='available' if available else 'unavailable',issues=sorted(set(issues))))
        for role,row in roles.items():
            if role not in ('main','draft'):continue
            reductions=row.get('all_reduce_calls',[])
            waits=[w for ar in reductions for w in ar.get('waits',[])]
            anchors.append(dict(step_id=sid,role=role,source_event_id=row['sync_event_id'],
                start_ns=row['sync_start_ns'],end_ns=row['sync_end_ns'],
                duration_ns=row['sync_end_ns']-row['sync_start_ns'] if available else None,
                all_reduce_ns=union((a['raw_start_ns'],a['raw_end_ns']) for a in reductions) if available else None,
                wait_ns=union((w['start_ns'],w['end_ns']) for w in waits) if available and waits else None,
                status='available' if available else 'unavailable',issues=sorted(set(issues)),
                host_pid=row.get('host_pid'),host_tid=row.get('host_tid'),
                parent_chain=row.get('parent_chain',[]),parent_functions=row.get('parent_functions',[]),
                all_reduce_calls=deepcopy(reductions),
                is_draft_model=role=='draft',flag_basis='recorded_argument' if row.get('recorded_is_draft_model') is not None else 'reviewed_source_and_parent_path',
                clock='rank_local_host_raw',boundary_kind='host_role_anchor',
                source_type='saved_source_and_parent_chain' if saved_evidence else 'reviewed_source_and_trace_parent_chain'))
    return dict(schema_version=1,rank_id=rank_id,anchors=anchors,step_pairs=summaries,
                observed_counts=observed,usable_counts={role:sum(a['role']==role and a['status']=='available' for a in anchors) for role in ('main','draft')},
                definition='CPU DP metadata synchronization; sync contains all_reduce and wait. Host boundaries locate roles; device events retain canonical attribution.')


def build_dp_sync(events, model):
    from .sync_alignment import extract_sync_pairs
    py=defaultdict(list)
    for i,e in enumerate(events):
        if e.get('cat')=='python_function' and 'Python id' in e.get('args',{}):
            py[e.get('pid'),e.get('tid'),e['args']['Python id']].append(i)
    pairs,unowned=extract_sync_pairs(events,model,py)
    result=project_sync_pairs(pairs,model['rank_id'])
    result['unowned_calls']=unowned
    result['sources']={k:deepcopy(v) for k,v in model.get('runtime_evidence',{}).get('sources',{}).items() if k in ('runner','proposer')}
    return result


def attach_dp_sync(drilldown, evidence):
    drilldown['dp_sync']=evidence
    usable={(a['step_id'],a['role']):a for a in evidence['anchors'] if a['status']=='available'}
    for row in drilldown.get('steps',[])+drilldown.get('calls',[]):
        anchor=usable.get((row['step_id'],row['scope']))
        if anchor:
            row['host_sync_event_id']=anchor['source_event_id']
            row['role_anchor_basis']='DP synchronization parent path; device bounds from canonical events'
    return drilldown
