"""Opt-in, reviewed runtime-source contracts. Never infer dynamic identity from code alone."""
import hashlib
import json
import shlex
from collections import Counter, defaultdict
from pathlib import Path

from .attribution import bounds

CONTRACT_PATH = Path(__file__).resolve().parents[1] / 'configs' / 'runtime-dspark-reviewed.json'


def script_parameters(path):
    """Read literal flags only; never execute shell or evaluate external variables."""
    text = Path(path).read_text(encoding='utf-8-sig')
    tokens = shlex.split(text.replace('\\\n', ' '), comments=True, posix=True)
    result = {}
    for i, token in enumerate(tokens):
        if not token.startswith('--'):
            continue
        name, equal, val = token.partition('=')
        if name in result:
            raise ValueError(f'Ambiguous repeated script flag: {name}; supply the actual single-run script')
        if not equal:
            val = tokens[i+1] if i+1 < len(tokens) and not tokens[i+1].startswith(('--', '2>', '|')) else True
        result[name] = val
    for flag in ('--speculative-config', '--compilation_config', '--additional-config'):
        if flag in result:
            result[flag] = json.loads(result[flag])
    return result


def snapshot(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def attach_runtime_evidence(model, events, runtime_root, script, config):
    """Attach source/config confirmation without changing causal confidences/members.

    Passing these paths declares that the user supplied the actual runtime tree.
    Reviewed source fingerprints gate automatic semantic confirmation. A changed
    source file needs renewed review, not a guessed promotion to verified.
    """
    root, script, config = (Path(p).resolve() for p in (runtime_root, script, config))
    for p in (script, config):
        if root not in p.parents:
            raise ValueError('Runtime script/config must be within the user-confirmed runtime root')
    reference = json.loads(CONTRACT_PATH.read_text(encoding='utf-8'))
    files = {}
    for key, spec in reference['files'].items():
        p = root / spec['path']
        item = dict(relative_path=spec['path'], expected_sha256=spec['sha256'], symbols=spec['symbols'])
        if p.is_file():
            item.update(snapshot(p))
            item['status'] = 'reviewed_source_match' if item['sha256'] == spec['sha256'] else 'source_changed_review_required'
        else:
            item.update(path=str(p), sha256=None, status='source_missing')
        files[key] = item
    def matched(*keys):
        return all(files[k]['status'] == 'reviewed_source_match' for k in keys)
    flags = script_parameters(script)
    cfg = json.loads(config.read_text(encoding='utf-8-sig'))
    spec = flags.get('--speculative-config', {})
    compilation = flags.get('--compilation_config', {})
    if not isinstance(spec, dict) or not isinstance(compilation, dict) or not isinstance(cfg, dict):
        raise ValueError('Runtime speculative, compilation and model configs must be objects')
    known_model = cfg.get('model_type') == 'deepseek_v4'
    if known_model:
        if type(cfg.get('num_hidden_layers')) is not int or cfg['num_hidden_layers'] <= 0:
            raise ValueError('Invalid runtime num_hidden_layers')
        if not isinstance(cfg.get('compress_ratios', []), list):
            raise ValueError('Invalid runtime compress_ratios')
    parallel_draft = known_model and spec.get('method') == 'dspark' and matched('dspark', 'proposer', 'spec_config')
    decode_contract = known_model and compilation.get('cudagraph_mode') == 'FULL_DECODE_ONLY' and matched('runner', 'graph', 'dispatch', 'graph_mode')
    state_contract = matched('runner', 'worker')
    output_contract = matched('output', 'worker', 'runner')
    py = defaultdict(list)
    replays = []
    for i, e in enumerate(events):
        a = e.get('args', {})
        if 'Python id' in a:
            py[(e['pid'], e['tid'], str(a['Python id']))].append(i)
        name = e.get('name', '').replace('\\', '/')
        if e.get('ph') == 'X' and 'torch_npu/npu/graphs.py(' in name and name.endswith(': replay'):
            replays.append(i)
    def ancestry(index):
        seen, result = set(), []
        while index not in seen:
            seen.add(index); result.append(index)
            e = events[index]
            ps = py.get((e['pid'], e['tid'], str(e.get('args', {}).get('Python parent id'))), [])
            if len(ps) != 1:
                break
            p = ps[0]
            if not (bounds(events[p])[0] <= bounds(e)[0] and bounds(e)[1] <= bounds(events[p])[1]):
                break
            index = p
        return result
    replay_parents = {i: ancestry(i) for i in replays}
    by_step = defaultdict(list)
    for f in model['forwards']:
        if len(f['cpu_step_ids']) == 1:
            by_step[f['cpu_step_ids'][0]].append(f)
    by_index = {r['source_index']: r for r in model['events']}
    chains = defaultdict(list)
    for c in model.get('association_chains', []):
        if len(c['cpu_step_ids']) == 1:
            chains[(c['cpu_step_ids'][0], c['kind'])].append(c)
    step_rows = []
    for s in model['steps']:
        sid = s['cpu_step_id']
        fs = by_step[sid]
        main = [f for f in fs if f['role'] == 'main_candidate']
        draft = [f for f in fs if f['role'] == 'draft_mtp_candidate']
        valid_replays = [i for i, parents in replay_parents.items() if s['source_index'] in parents
                         and any(events[j].get('name','').endswith(': _model_forward') for j in parents)]
        matching = [c for c in chains[(sid, 'graph_activation')] if c.get('device_forward_id') in {f['device_forward_id'] for f in main}]
        valid_main = len(main) == len(valid_replays) == len(matching) == 1
        sample_index = int(s['sample_event_id'].rsplit(':',1)[1]) if s.get('sample_event_id') else None
        valid_drafts = [f for f in draft if f.get('source_call_index') is not None
                        and sample_index is not None and sample_index in ancestry(f['source_call_index'])
                        and '/deepseek_v4/dspark.py(' in events[f['source_call_index']]['name'].replace('\\','/')]
        if state_contract and len(chains[(sid, 'execute_sample_state')]) == 1:
            s['execution_contract'] = 'source_confirmed_trace_matched'
        if decode_contract and valid_main:
            s.update(phase='decode_path', phase_evidence='runtime_source_config_and_observed_replay_branch',
                     phase_scope='uniform_decode_execution_path_not_request_token_phase', request_phase='unknown')
        for f in fs:
            role_sources = 'runner,graph,dispatch,layer' if f in main else 'dspark,proposer,spec_config'
            verified = (f in main and valid_main and known_model and matched('runner','graph','dispatch','layer')) or (f in valid_drafts and parallel_draft)
            if verified:
                f.update(role_verified=True, role_verification_scope='source_model_role_not_membership_completeness',
                         role_evidence='user_confirmed_runtime_source_and_trace_parent_chain:'+role_sources,
                         phase=s['phase'])
            if f['role'] == 'graph_unknown':
                names = Counter(by_index[i]['name'] for i in f['member_indices'])
                if names and set(names) <= {'DAVID_EVENT_RESET','NOTIFY_RECORD'}:
                    f['semantic_role'] = 'graph_synchronization_management'
                    f['role_evidence'] = 'observed_reset_notify_members_only; not_model_forward'
        output_confirmed = output_contract and len(chains[(sid,'output_event_object')]) == 1
        s['output_contract'] = 'source_confirmed_record_then_sync; object_epoch_mapping_reconstructed' if output_confirmed else 'not_confirmed'
        step_rows.append(dict(cpu_step_id=sid, phase=s['phase'], phase_scope=s.get('phase_scope','unknown'),
                              execution_contract=s.get('execution_contract','not_confirmed'),
                              main_role_confirmed=bool(valid_main and any(f.get('role_verified') for f in main)),
                              draft_role_confirmed=bool(draft) and all(f.get('role_verified') for f in draft),
                              main_forward_ids=[f['device_forward_id'] for f in main],
                              draft_forward_ids=[f['device_forward_id'] for f in draft],
                              replay_event_ids=[f"{model['rank_id']}:event:{i}" for i in valid_replays],
                              output_contract=s['output_contract'],
                              membership_quality=s['association_confidence'], clock_status=s['clock_comparability']))
    rules = []
    def rule(key, status, sources, conclusion, remaining):
        rules.append(dict(rule=key, status=status, source_keys=sources, conclusion=conclusion, remaining=remaining))
    def yes(value): return 'source_contract_confirmed' if value else 'not_confirmed'
    rule('execute_sample', yes(state_contract), ['runner','worker'],
         'execute stores one ExecuteModelState; sample unpacks and clears it; worker serially dispatches calls. Trace parent/thread/nonoverlap checks remain required.',
         'No explicit runner/state generation in trace; per-instance reconstruction is not a request ID.')
    rule('decode_phase', yes(decode_contract), ['runner','graph','dispatch','graph_mode'],
         'FULL_DECODE_ONLY replay in execute->_model_forward implies the registered uniform decode execution route.',
         'Not per-request token phase: source allows stateful P/D handoff; actual inputs, warmup and accepted counts not recorded.')
    rule('dspark_role', yes(parallel_draft), ['dspark','proposer','spec_config'],
         'DSpark forward invokes its model once; parallel drafting returns candidates without the serial remaining-token loop.',
         'Configured candidates do not prove accepted tokens. Main verifies prior candidates; draft proposes for subsequent execution.')
    rule('output', yes(output_contract), ['output','worker'],
         'Async output waits current stream, copies to CPU, records event; get_output synchronizes the recorded event before CPU output conversion.',
         'Event address epoch identifies observed pairing but missing handle generation/capture completeness remains.')
    rule('layer_attention_moe', yes(known_model and matched('layer','dspark')), ['layer','dspark'],
         'DecoderLayer.forward: hc_pre -> input norm -> self_attn -> hc_post -> hc_pre -> post-attn norm -> mlp -> hc_post. The supported stage algorithm validates pairs and operator markers.',
         'Window intersection across streams is temporal, not a CPU causal edge; shape/config-based operator substep naming remains heuristic.')
    rule('graph_membership', 'reconstructed_runtime_identity', ['graph'],
         'Device Model Id/connection/task sequence + unique MODEL_EXECUTE anchor associate graph members; host intervals never clip devices.',
         'No explicit replay generation/model-handle bridge per member. Code alone cannot supply absent runtime IDs.')
    rule('host_stages', 'observed_function_boundaries', ['runner','output','dspark'],
         'Host phase durations are recorded function intervals; source confirms their purpose. Python parents or unique same-thread containment attach them.',
         'Containment alone does not prove a missing call edge; nested durations are not additive; Tokenizer/Scheduler may be outside capture scope.')
    rule('copies', 'linked_events_with_source_direction', ['runner','output'],
         'Input preparation links H2D; AsyncGPUModelRunnerOutput source explicitly requests device-to-CPU nonblocking copies.',
         'Pointer/buffer identity and cross-clock completion delay cannot be reconstructed solely from source.')
    rule('communication_top', 'configured_statistics_not_latency_inference', [],
         'Communication uses configured categories on uniquely owned events, one device clock per partition. Top shares use deduplicated included kernel-time denominators.',
         'Fusion is not pure network time; rankings cover stage subset; cannot infer critical path or accepted-token cost.')
    rule('capture_clock_missing', 'not_recorded', [],
         'Same-side measured spans and union/sum remain usable; 35 or other missing-identity tasks are not fabricated lost kernels.',
         'Clock calibration, event loss/completeness, actual request/token counts and unlinked records require capture markers.')
    evidence = dict(schema_version=1, adapter=reference['adapter'], source_authority='user_confirmed_runtime_tree',
                    runtime_root=str(root), script=snapshot(script), model_config=snapshot(config),
                    reviewed_contract_sha256=snapshot(CONTRACT_PATH)['sha256'], sources=files,
                    parameters={k:v for k,v in flags.items() if k in ('--speculative-config','--compilation_config','--additional-config',
                        '--data-parallel-size','--data-parallel-size-local','--tensor-parallel-size','--async-scheduling','--load-format','--max-num-seqs')},
                    model_fields={k:cfg.get(k) for k in ('model_type','num_hidden_layers','num_nextn_predict_layers','compress_ratios',
                        'n_mtp_layers','dspark_num_mtp_layers','dspark_block_size','dspark_target_layer_ids')},
                    derived_config=dict(main_layer_count=cfg.get('num_hidden_layers'),
                        dspark_layer_count=int((cfg.get('n_mtp_layers') if cfg.get('n_mtp_layers') is not None
                            else cfg.get('dspark_num_mtp_layers', 3)) or 3) if parallel_draft else None,
                        dspark_candidate_count=spec.get('num_speculative_tokens'),
                        main_compress_ratios=(cfg.get('compress_ratios') or [])[:cfg.get('num_hidden_layers',0)],
                        dspark_layer_count_rule='n_mtp_layers else dspark_num_mtp_layers default3; not num_nextn_predict_layers'),
                    rules=rules, steps=step_rows,
                    warning='Source contract confirmation is distinct from dynamic event identity, request phase and capture completeness.')
    model['runtime_evidence'] = evidence
    model['metadata'].update(source_compatibility='user_confirmed_runtime_tree; reviewed source fingerprints recorded; dynamic gaps remain separate',
                             phase='per_step_source_contract' if any(s['phase'] != 'unknown' for s in model['steps']) else 'unknown',
                             runtime_source_status_counts=dict(Counter(x['status'] for x in files.values())),
                             phase_counts=dict(Counter(s['phase'] for s in model['steps'])))
    return model
