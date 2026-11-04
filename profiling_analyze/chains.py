"""Additional Ascend execution chains; explicit edges and inferences stay separate."""
import bisect
import re
from collections import Counter, defaultdict
from .interval_index import ContainmentIndex


def enrich(model, events):
    from .attribution import bounds, union
    prefix = model['rank_id']
    eid = lambda i: f'{prefix}:event:{i}'
    py = defaultdict(list)
    host_threads = defaultdict(set)
    runtime = defaultdict(list)
    queue_flows = defaultdict(lambda: defaultdict(list))
    samples, replays, records, synchronizes = [], [], [], []
    output_loops = []
    object_pattern = re.compile(r'^<built-in method (record|synchronize) of Event object at (0x[0-9a-fA-F]+)>$')
    for i, event in enumerate(events):
        args = event.get('args', {})
        call_name = event.get('name', '').replace('\\', '/')
        if 'multiproc_executor.py(' in call_name and call_name.endswith(': async_output_busy_loop'):
            output_loops.append((i, event))
        if 'Python id' in args:
            py[(event['pid'], event['tid'], str(args['Python id']))].append(i)
            host_threads[event['tid']].add(event['pid'])
        if event.get('cat') == 'async_task_queue' and event.get('name') == 'enqueue_to_dequeue' and event.get('ph') in ('s', 'f'):
            queue_flows[(event['pid'], str(event.get('id')), event.get('scope', ''))][event['ph']].append(i)
        if event.get('ph') != 'X':
            continue
        name = event['name'].replace('\\', '/')
        if 'model_runner_v1.py(' in name and name.endswith(': sample_tokens'):
            samples.append(i)
        if 'torch_npu/npu/graphs.py(' in name and name.endswith(': replay'):
            replays.append(i)
        match = object_pattern.match(name)
        if match:
            (records if match[1] == 'record' else synchronizes).append((i, match[2]))
        if name.startswith('AscendCL@') and 'connection_id' in args:
            runtime[str(args['connection_id'])].append(i)

    def ancestors(index):
        seen, result = set(), []
        while index not in seen:
            seen.add(index)
            result.append(index)
            e = events[index]
            parent = py.get((e['pid'], e['tid'], str(e.get('args', {}).get('Python parent id'))), [])
            if len(parent) != 1:
                break
            p = parent[0]
            if not (bounds(events[p])[0] <= bounds(e)[0] and bounds(e)[1] <= bounds(events[p])[1]):
                break
            index = p
        return result

    def is_call(index, fragment, suffix):
        name = events[index].get('name', '').replace('\\', '/')
        return fragment in name and name.endswith(': ' + suffix)

    def find_parent(index, fragment, suffix):
        matches = [i for i in ancestors(index) if is_call(i, fragment, suffix)]
        return matches[0] if matches else None

    def edge(kind, indices, owners, quality, reason, **kwargs):
        row = dict(chain_id=f'{prefix}:chain:{len(chains):06d}', kind=kind,
                   source_event_ids=[eid(i) for i in indices], source_indices=indices,
                   cpu_step_ids=sorted(owners), quality=quality, reason=reason, **kwargs)
        chains.append(row)
        return row['chain_id']

    chains, ledger = [], []
    def missing(kind, indices, reason, **kwargs):
        ledger.append(dict(kind=kind, source_event_ids=[eid(i) for i in indices], reason=reason, **kwargs))

    step_by_source = {s['source_index']: s for s in model['steps']}
    step_by_id = {s['cpu_step_id']: s for s in model['steps']}
    sample_owner = {}
    by_thread = defaultdict(list)
    for index in list(step_by_source) + samples:
        e = events[index]
        by_thread[(e['pid'], e['tid'])].append(index)
    # The runner stores one execute_model_state and clears it on sample_tokens.
    # This is a source-derived state-machine inference, not request-ID evidence.
    for thread, indices in by_thread.items():
        pending = None
        poisoned = False
        for index in sorted(indices, key=lambda i: bounds(events[i])[0]):
            if index in step_by_source:
                if pending is not None:
                    missing('state_conflict', [pending, index], 'execute_state_overwritten_before_sample')
                    poisoned = True
                pending = index
                continue
            if pending is None or poisoned:
                missing('sample_unmapped', [index], 'missing_or_overwritten_execute_state')
                pending, poisoned = None, False
                continue
            execution_loop = find_parent(pending, 'multiproc_executor.py(', 'worker_busy_loop')
            sample_loop = find_parent(index, 'multiproc_executor.py(', 'worker_busy_loop')
            if execution_loop is None or sample_loop != execution_loop or bounds(events[pending])[1] > bounds(events[index])[0]:
                missing('sample_unmapped', [pending, index], 'worker_parent_or_nonoverlap_state_contract_not_observed')
            else:
                sid = step_by_source[pending]['cpu_step_id']
                sample_owner[index] = sid
                cid = edge('execute_sample_state', [pending, index, execution_loop], [sid], 'inferred',
                           'single_runner_ephemeral_state_set_execute_consumed_and_cleared_sample')
                step_by_id[sid].update(sample_event_id=eid(index), sample_end_ns=bounds(events[index])[1],
                                      sample_association='source_state_machine_inferred', sample_chain_id=cid)
            pending = None
        if pending is not None:
            missing('sample_missing', [pending], 'capture_ends_or_sample_not_recorded')

    contexts = defaultdict(list)
    for index, step in step_by_source.items():
        contexts[(events[index]['pid'], events[index]['tid'])].append((index, step['cpu_step_id'], 'evidence_linked'))
    for index, sid in sample_owner.items():
        contexts[(events[index]['pid'], events[index]['tid'])].append((index, sid, 'inferred'))

    def context(index, allow_runtime=False):
        e = events[index]
        pid, tid = e['pid'], e['tid']
        identity_scope = e.get('args', {}).get('Thread Id', tid)
        if allow_runtime and str(identity_scope) != str(tid):
            return []
        if allow_runtime:
            pids = host_threads.get(tid, set())
            if len(pids) != 1:
                return []
            pid = next(iter(pids))
        left, right = bounds(e)
        return [(i, sid, quality) for i, sid, quality in contexts.get((pid, tid), [])
                if bounds(events[i])[0] <= left < bounds(events[i])[1] and right <= bounds(events[i])[1]]

    queue_context = defaultdict(list)
    all_queue_spans = defaultdict(list)
    dequeue_spans = defaultdict(list)
    for i, e in enumerate(events):
        if e.get('ph') == 'X' and e.get('name', '').startswith('Dequeue@'):
            dequeue_spans[(e['pid'], e['tid'], bounds(e)[0])].append(i)
    for key, phases in queue_flows.items():
        if len(phases['s']) != 1 or len(phases['f']) != 1:
            missing('queue_flow_ambiguous', phases['s']+phases['f'], 'queue_id_reused_or_endpoint_missing')
            continue
        source, target = phases['s'][0], phases['f'][0]
        owners = context(source)
        t = events[target]
        spans = dequeue_spans.get((t['pid'], t['tid'], bounds(t)[0]), [])
        if len(spans) == 1:
            all_queue_spans[t['tid']].append((spans[0], source, target))
        if len(owners) != 1 or len(spans) != 1:
            continue
        parent, sid, quality = owners[0]
        span = spans[0]
        cid = edge('queue_submission', [parent, source, target, span], [sid], quality,
                   'unique_pid_scoped_enqueue_to_dequeue_flow_and_exact_dequeue_start')
        queue_context[(t['pid'], t['tid'])].append((bounds(events[span]), sid, quality, cid, span))
    queue_starts = {}
    queue_evidence_index = {tid: ContainmentIndex((bounds(events[span])[0], bounds(events[span])[1],
                                                  (span, source, target)) for span, source, target in spans)
                            for tid, spans in all_queue_spans.items()}
    queue_evidence_cache = {}
    for key, spans in queue_context.items():
        spans.sort()
        queue_starts[key] = [span[0][0] for span in spans]

    device_rows = {a['source_index']: a for a in model['events']}
    for row in device_rows.values():
        row['association_chain_ids'] = []
        row['association_evidence'] = ['direct_execute_flow'] if row['cpu_step_ids'] else []

    def assign(index, owners, quality, chain, reason):
        row = device_rows[index]
        previous = set(row['cpu_step_ids'])
        row['cpu_step_ids'] = sorted(previous | set(owners))
        row['association_chain_ids'].append(chain)
        row['association_evidence'].append(reason)
        if len(row['cpu_step_ids']) != 1:
            row['association_confidence'] = 'conflict'
        elif previous and row['association_confidence'] == 'evidence_linked':
            pass
        else:
            row['association_confidence'] = quality

    # Existing unique host-to-device flows can originate in sampling, not execute.
    for link in model['flow_links']:
        owners = context(link['source_index'])
        if len(owners) != 1:
            continue
        parent, sid, quality = owners[0]
        cid = edge('context_device_flow', [parent, link['source_index'], link['device_index']], [sid], quality,
                   'unique_flow_source_inside_execute_or_state_associated_sample')
        assign(link['device_index'], [sid], quality, cid, 'context_device_flow')

    # Runtime pseudo-processes carry actual host Thread Id. Only unique host-tid
    # scope is accepted; this namespace bridge remains inferred.
    for index, row in device_rows.items():
        connection = events[index].get('args', {}).get('connection_id')
        candidates = runtime.get(str(connection), []) if connection is not None else []
        if len(candidates) != 1:
            continue
        api = candidates[0]
        owners = context(api, allow_runtime=True)
        parent_ids = []
        if len(owners) == 1:
            parent, sid, _ = owners[0]
            parent_ids = [parent, api, index]
        elif not owners:
            event = events[api]
            pids = host_threads.get(event['tid'], set())
            if len(pids) != 1:
                continue
            key = (next(iter(pids)), event['tid'])
            spans = queue_context.get(key, [])
            pos = bisect.bisect_right(queue_starts.get(key, []), bounds(event)[0])
            matches = [r for r in spans[max(0, pos-2):pos] if r[0][0] <= bounds(event)[0] and bounds(event)[1] <= r[0][1]]
            if len(matches) != 1:
                continue
            _, sid, _, queue_id, span = matches[0]
            parent_ids = [span, api, index]
        if parent_ids:
            cid = edge('runtime_connection', parent_ids, [sid], 'inferred',
                       'unique_connection_id_runtime_to_device_and_unique_host_thread_context')
            assign(index, [sid], 'inferred', cid, 'runtime_connection')

    # Device-only activation evidence: a main replay starts during MODEL_EXECUTE;
    # later same-model groups must lie wholly in its unique activation interval.
    anchors = defaultdict(list)
    for index, row in device_rows.items():
        if events[index]['name'] == 'MODEL_EXECUTE' and len(row['cpu_step_ids']) == 1 and row['association_confidence'] != 'conflict':
            anchors[row['pid']].append(index)
    for indices in anchors.values():
        indices.sort(key=lambda i: bounds(events[i])[0])
    main_anchors = {}
    for forward in model['forwards']:
        if forward['role'] != 'main_candidate' or forward['association_confidence'] == 'conflict':
            continue
        key = forward['graph_key']
        matches = [i for i in anchors[key[0]] if bounds(events[i])[0] <= forward['device_start_ns'] < bounds(events[i])[1]]
        if len(matches) == 1:
            main_anchors.setdefault((key[0], key[1], matches[0]), []).append(forward)
        else:
            missing('graph_anchor_missing', forward['member_indices'][:1], 'no_unique_MODEL_EXECUTE_enclosing_main_replay_start', device_forward_id=forward['device_forward_id'])
    for key, forwards in main_anchors.items():
        if len(forwards) != 1:
            missing('graph_anchor_ambiguous', [key[2]], 'multiple_main_graphs_share_launch_without_model_handle')
            continue
        pid, model_id, anchor = key
        sequence = anchors[pid]
        position = sequence.index(anchor)
        next_start = bounds(events[sequence[position+1]])[0] if position+1 < len(sequence) else None
        sid = device_rows[anchor]['cpu_step_ids'][0]
        selected = [f for f in model['forwards'] if f['graph_key'] and f['graph_key'][:2] == [pid, model_id]
                    and f['association_confidence'] != 'conflict' and f['device_start_ns'] >= bounds(events[anchor])[0]
                    and (next_start is None or f['device_end_ns'] <= next_start)]
        for forward in selected:
            # Require exactly one replay of each connection within activation.
            if sum(f['graph_key'] == forward['graph_key'] for f in selected) != 1:
                continue
            cid = edge('graph_activation', [anchor]+forward['member_indices'][:1], [sid], 'inferred',
                       'device_MODEL_EXECUTE_overlap_main_start_and_consistent_model_replay_activation',
                       device_forward_id=forward['device_forward_id'], next_anchor_event_id=eid(sequence[position+1]) if next_start is not None else None)
            for index in forward['member_indices']:
                assign(index, [sid], 'inferred', cid, 'graph_activation')

    # A Python Event address is scoped to pid and its record epoch. All record
    # calls (including other users/reused addresses) participate in epoch checks.
    record_by_object = defaultdict(list)
    for index, address in records:
        record_by_object[(events[index]['pid'], address)].append(index)
    output_matches = defaultdict(list)
    for index, address in synchronizes:
        output = find_parent(index, 'gpu_model_runner.py(', 'get_output')
        if output is None:
            continue
        key = (events[index]['pid'], address)
        candidates = sorted(record_by_object[key], key=lambda i: bounds(events[i])[0])
        prior = [i for i in candidates if bounds(events[i])[1] <= bounds(events[index])[0]]
        if not prior:
            missing('output_record_missing', [output, index], 'synchronization_object_has_no_prior_record', event_object=address)
            continue
        record = prior[-1]
        # A re-record concurrent with synchronize invalidates object-generation attribution.
        if any(bounds(events[i])[0] < bounds(events[index])[1] and bounds(events[i])[1] > bounds(events[index])[0] for i in candidates if i != record):
            missing('output_record_conflict', [record, output, index], 'event_rerecorded_during_synchronize', event_object=address)
            continue
        constructor = find_parent(record, 'gpu_model_runner.py(', '__init__')
        sample = find_parent(record, 'model_runner_v1.py(', 'sample_tokens')
        if constructor is None or sample not in sample_owner:
            missing('output_record_unmapped', [record, output, index], 'record_not_in_state_associated_async_output_constructor', event_object=address)
            continue
        sid = sample_owner[sample]
        cid = edge('output_event_object', [sample, constructor, record, index, output], [sid], 'inferred',
                   'pid_scoped_Event_record_epoch_matches_synchronize_and_verified_python_parent_chains',
                   event_object=address, identity_quality='observed_object_address_epoch_not_request_id')
        output_matches[sid].append((output, cid))
    mapped_outputs = set()
    for sid, matches in output_matches.items():
        if len(matches) != 1:
            missing('output_multiple', [i for i, _ in matches], 'multiple_outputs_for_cpu_candidate', cpu_step_id=sid)
            continue
        output, cid = matches[0]
        mapped_outputs.add(output)
        step_by_id[sid].update(output_end_ns=bounds(events[output])[1], output_event_id=eid(output),
                              output_association='event_object_epoch_plus_runner_state_inferred', output_chain_id=cid)

    for forward in model['forwards']:
        call = forward['source_call_index']
        if call is not None:
            sample = find_parent(call, 'model_runner_v1.py(', 'sample_tokens')
            if sample in sample_owner:
                sid = sample_owner[sample]
                cid = edge('draft_python_parent', ancestors(call)[:ancestors(call).index(sample)+1], [sid], 'inferred',
                           'draft_forward_parent_chain_to_state_associated_sample', device_forward_id=forward['device_forward_id'])
                for index in forward['member_indices']:
                    assign(index, [sid], 'inferred', cid, 'draft_python_parent')
                forward['role_evidence'] = 'observed_dspark_forward_under_propose_draft_token_ids_not_verified_MTP_algorithm'
        forward['cpu_step_ids'] = sorted({s for i in forward['member_indices'] for s in device_rows[i]['cpu_step_ids']})
        qualities = {device_rows[i]['association_confidence'] for i in forward['member_indices']}
        forward['step_association_confidence'] = ('inferred' if forward['cpu_step_ids'] and 'conflict' not in qualities
                                                 and len(forward['cpu_step_ids']) == 1 else 'conflict' if forward['cpu_step_ids'] else 'unknown')
        forward['unmapped_member_count'] = sum(not device_rows[i]['cpu_step_ids'] for i in forward['member_indices'])

    for row in device_rows.values():
        row['exclusion_reason'] = '' if len(row['cpu_step_ids']) == 1 and row['association_confidence'] != 'conflict' else 'no_unique_cpu_owner'
        if row['cpu_step_ids']:
            crossed = [sid for sid in row['cpu_step_ids'] if row['end_ns'] > step_by_id[sid]['execute_end_ns']]
            if crossed:
                row['cross_boundary_cpu_step_ids'] = crossed
                row['cross_boundary_semantics'] = 'raw_timestamp_comparison_only_clock_alignment_unverified'
        if not row['cpu_step_ids']:
            args = events[row['source_index']].get('args', {})
            if str(args.get('connection_id')) in runtime:
                reason = 'runtime_connection_present_but_submission_context_unresolved'
            else:
                reason = 'no_usable_runtime_connection_or_context_device_flow'
            evidence_indices = [row['source_index']]
            apis = runtime.get(str(args.get('connection_id')), [])
            if len(apis) == 1:
                api = apis[0]
                evidence_indices.append(api)
                if api not in queue_evidence_cache:
                    api_event = events[api]
                    lookup = queue_evidence_index.get(api_event['tid'])
                    queue_evidence_cache[api] = lookup.containing(*bounds(api_event)) if lookup else []
                matches = queue_evidence_cache[api]
                if len(matches) == 1:
                    span, source, target = matches[0]
                    evidence_indices += [span, source, target]
                    loop = find_parent(source, 'multiproc_executor.py(', 'async_output_busy_loop')
                    # Flow events have no Python id; check the enclosing loop
                    # on the exact host thread, not an adjacent output call.
                    loops = [i for i, e in output_loops
                             if (e.get('pid'), e.get('tid')) == (events[source]['pid'], events[source]['tid'])
                             and bounds(e)[0] <= bounds(events[source])[0] < bounds(e)[1]]
                    if len(loops) == 1:
                        evidence_indices.append(loops[0])
                        reason = 'async_output_thread_record_outside_step_context_no_python_record_parent_or_request_id'
            missing('device_unmapped', evidence_indices, reason, name=row['name'], start_ns=row['start_ns'],
                    stream=row['stream'], connection_id=args.get('connection_id'), device_forward_ids=row['device_forward_ids'])
    for step in model['steps']:
        sid = step['cpu_step_id']
        selected = [r for r in device_rows.values() if r['cpu_step_ids'] == [sid] and r['association_confidence'] != 'conflict']
        intervals = [(r['start_ns'], r['end_ns']) for r in selected]
        step.update(associated_device_start_ns=min((a for a,b in intervals), default=None),
                    associated_device_end_ns=max((b for a,b in intervals), default=None),
                    associated_device_count=len(selected), associated_device_busy_ns=union(intervals),
                    associated_operator_sum_ns=sum(b-a for a,b in intervals),
                    associated_device_span_ns=max(b for a,b in intervals)-min(a for a,b in intervals) if intervals else None,
                    inferred_device_count=sum(r['association_confidence']=='inferred' for r in selected),
                    evidence_linked_device_count=sum(r['association_confidence']=='evidence_linked' for r in selected),
                    device_forward_ids=sorted({f for r in selected for f in r['device_forward_ids']}))
        blockers = ['capture_completeness_not_recorded', 'host_device_clock_alignment_not_recorded']
        if step.get('inferred_device_count'):
            blockers.append('association_contains_source_or_graph_inference')
        if not step['output_event_id']:
            blockers.append('output_record_chain_missing')
        step.update(association_confidence='inferred' if step['inferred_device_count'] else 'evidence_linked_partial' if selected else 'unknown',
                    association_completeness='observed_forward_and_output_chains' if step['device_forward_ids'] and step['output_event_id'] else 'missing_chain',
                    exclusion_reason=';'.join(blockers), completeness_blockers=blockers)
    # Keep base issue diagnostics but mark resolved ones instead of leaving a
    # contradictory active unknown ledger beside the improved associations.
    for issue in model['issues']:
        ids = issue.get('source_event_ids', [])
        resolved = any(eid(i) in ids for i in mapped_outputs) if issue['reason']=='output_has_no_verified_cpu_step_link' else False
        if issue['reason'] == 'submission_in_multiple_or_no_cpu_candidate':
            referenced = [r for r in (device_rows.get(int(value.rsplit(':', 1)[-1])) for value in ids) if r is not None]
            resolved = any(r['cpu_step_ids'] and r['association_confidence'] != 'conflict' for r in referenced)
        issue['resolution'] = 'inferred_chain_available' if resolved else 'original_observation'
    for index, row in device_rows.items():
        if row.get('cross_boundary_cpu_step_ids'):
            model['issues'].append(dict(kind='cross_boundary', source_event_ids=[eid(index)],
                                       reason='enriched_membership_extends_beyond_execute_return_raw_clocks_unverified',
                                       cpu_step_ids=row['cpu_step_ids'], device_forward_ids=row['device_forward_ids'],
                                       resolution='observed_not_an_assignment_error'))
    model['association_chains'] = chains
    model['missing_evidence'] = ledger
    model['metadata']['baseline_association_counts'] = model['metadata']['association_counts']
    model['metadata'].update(graph_policy='device repeated signatures preserve graph membership; unique MODEL_EXECUTE overlap and per-model activation infer CPU ownership without CPU clipping',
                             issue_counts=dict(Counter(i['kind'] for i in model['issues'])),
                             association_counts=dict(Counter(r['association_confidence'] for r in device_rows.values())),
                             chain_counts=dict(Counter(c['kind'] for c in chains)),
                             missing_evidence_counts=dict(Counter(i['reason'] for i in ledger)),
                             output_chain_count=len(mapped_outputs), mapped_forward_count=sum(bool(f['cpu_step_ids']) for f in model['forwards']),
                             association_rules_version=2,
                             inference_policy='runner state machine, runtime host-thread bridge, graph device activation and Event address epochs remain inferred; no FIFO output pairing',
                             source_compatibility='local source symbols inspected; deployed commit not recorded; phase and MTP semantics remain unverified')
    return model
