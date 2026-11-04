"""Cross-rank operator totals and per-rank means over a common step set."""
from collections import defaultdict
from pathlib import Path
import gc
import json

from .operator_layers import build_layer_samples, select_layer_samples
from .variants import aggregate, identity, descriptor


def operator_samples(rows, kernels, ordered):
    by_step, matched = defaultdict(list), {}
    for row in rows:
        by_step[row['owner']].append(row)
    for kernel in kernels:
        if kernel['status'] == 'matched':
            matched[kernel['source_event_id']] = kernel
    samples = []
    for sid in ordered:
        for scope in ('model', 'main', 'draft'):
            selected = [r for r in by_step[sid] if r['scope'] in (('main', 'draft') if scope == 'model' else (scope,))]
            expected = [r for r in selected if r['operator']]
            records = [matched[r['source_event_id']] for r in expected if r['source_event_id'] in matched]
            samples.append(dict(step_id=sid, scope=scope, complete=bool(selected) and len(records)==len(expected),
                expected_count=len(expected), matched_count=len(records),
                missing_event_ids=[r['source_event_id'] for r in expected if r['source_event_id'] not in matched],
                operators=aggregate(records)))
    return samples


def build_operator_report(events, model, kernel_path, communication_config=None):
    from .workload_data import _EvidenceCatalog, _event_rows, _match_kernels, _jsonable
    from .step_statistics import validate_model
    from .communication_rules import load_config
    steps, device_events, forwards = validate_model(model, events)
    config = load_config(communication_config)
    rows = _event_rows(events, device_events, forwards, config)
    # Operator counts/times do not require a hardware or FLOP estimate.
    kernels = _match_kernels(kernel_path, rows, lambda raw: {}, _EvidenceCatalog())
    ordered = sorted(steps, key=lambda sid: (steps[sid]['execute_start_ns'], steps[sid]['source_index']))
    return _jsonable(dict(schema_version=2, grouping='name_shape_dtype_format', metadata=dict(rank_id=model['rank_id'], trace_digest=model['trace_digest'],
        config_hash=config.config_hash), steps=[dict(step_id=sid) for sid in ordered],
        samples=operator_samples(rows, kernels, ordered),
        layers=build_layer_samples(rows, kernels, ordered, model)))


def build_rank_operators(reports, overview):
    sources = {s['rank_id']: s for s in overview['sources']}
    samples, layer_samples, definitions = [], [], None
    grouping_modes = set()
    for rank, report in reports.items():
        if rank not in sources or any(report['metadata'][k] != sources[rank][k] for k in ('trace_digest', 'config_hash')):
            raise ValueError('Operator input does not match aligned trace/configuration')
        ids = {s['step_id'] for s in report['steps']}
        expected = {g['rank_steps'][rank] for g in overview['aligned_steps'] if rank in g['rank_steps']}
        if not expected <= ids:
            raise ValueError('Operator input lacks mapped canonical steps')
        seen = set()
        for sample in report['samples']:
            pair = sample['step_id'], sample['scope']
            if pair in seen or pair[0] not in ids or pair[1] not in ('model', 'main', 'draft'):
                raise ValueError('Invalid or duplicate operator sample')
            seen.add(pair)
            names = set()
            for operator in sample['operators']:
                grouping_modes.add(bool(operator.get('variant_id')))
                if identity(operator) in names or type(operator['count']) is not int or operator['count'] <= 0 or type(operator['duration_ns']) is not int or operator['duration_ns'] < 0:
                    raise ValueError('Invalid or duplicate operator aggregate')
                names.add(identity(operator))
            if (sum(o['count'] for o in sample['operators']) != sample['matched_count']
                    or sample['matched_count'] > sample['expected_count']
                    or (sample['complete'] and sample['matched_count'] != sample['expected_count'])):
                raise ValueError('Inconsistent operator coverage')
            samples.append(dict(rank_id=rank, **sample))
        layers = report.get('layers', {})
        if layers.get('definitions'):
            if definitions is not None and definitions != layers['definitions']:
                raise ValueError('Layer definitions differ across ranks')
            definitions = layers['definitions']
            seen_layers = set()
            partition_totals = defaultdict(lambda: defaultdict(lambda: [0,0]))
            for sample in layers['samples']:
                key = sample['step_id'], sample['scope'], sample['partition']
                valid = {d['id'] for d in definitions if key[1]=='model' or d['scope']==key[1]} | {'outside'}
                if key in seen_layers or key[:2] not in seen or key[2] not in valid:
                    raise ValueError('Invalid or duplicate layer sample')
                seen_layers.add(key)
                names = set()
                for op in sample['operators']:
                    if identity(op) in names or type(op['duration_ns']) is not int or op['duration_ns']<0 or type(op['count']) is not int or op['count']<=0:
                        raise ValueError('Invalid layer operator aggregate')
                    names.add(identity(op))
                    totals = partition_totals[key[:2]][identity(op)]
                    totals[0] += op['duration_ns']
                    totals[1] += op['count']
                if (sum(o['count'] for o in sample['operators']) != sample['matched_count']
                        or sample['matched_count']>sample['expected_count']
                        or (sample['complete'] and sample['matched_count']!=sample['expected_count'])):
                    raise ValueError('Inconsistent layer operator coverage')
                layer_samples.append(dict(rank_id=rank, **sample))
            for sample in report['samples']:
                actual = dict(partition_totals[sample['step_id'],sample['scope']])
                expected_ops = {identity(o):[o['duration_ns'],o['count']] for o in sample['operators']}
                if actual != expected_ops:
                    raise ValueError('Layer partitions do not conserve overall operators')
    if len(grouping_modes)>1:
        raise ValueError('Cannot mix name-only and variant operator samples; regenerate the legacy reports')
    return dict(schema_version=2, grouping='name_shape_dtype_format' if True in grouping_modes else 'legacy_name_only', rank_ids=overview['rank_ids'], available_rank_ids=list(reports), samples=samples,
        layers=dict(definitions=definitions or [],samples=layer_samples),
        mean_definition='sum of rank-local cumulative operator times / common complete rank count; not per-call or per-step mean',
        coverage_policy='Use ranks with complete CSV matching for every selected step in the selected scope; absent identities in these observed samples are zero')


def operator_statistics(data, overview, scope, selection='overview', layer='all'):
    groups = [g for g in overview['aligned_steps'] if not g['excluded_from_overview'] and (selection=='overview' or g['step_id']==selection)]
    samples, divisor = select_layer_samples(data,scope,layer)
    index = {(s['rank_id'], s['step_id']): s for s in samples if s['scope']==scope}
    included, excluded, descriptors = {}, {}, {}
    for rank in data['rank_ids']:
        selected = [index.get((rank,g['rank_steps'].get(rank))) for g in groups]
        if not selected or any(s is None or not s['complete'] for s in selected):
            excluded[rank] = 'no_eligible_steps' if not groups else 'missing_or_incomplete_operator_samples'
            continue
        operators = {}
        for sample in selected:
            for op in sample['operators']:
                key = identity(op)
                if key in descriptors and descriptors[key] != descriptor(op):
                    raise ValueError('Inconsistent operator variant identity')
                descriptors[key] = descriptor(op)
                row = operators.setdefault(key, dict(duration_ns=0,count=0))
                row['duration_ns'] += op['duration_ns']
                row['count'] += op['count']
        if divisor != 1:
            operators = {name:{key:value/divisor for key,value in op.items()} for name,op in operators.items()}
        included[rank] = operators
    names = sorted({name for values in included.values() for name in values})
    result = []
    for name in names:
        values = {rank: ops.get(name,dict(duration_ns=0,count=0)) for rank,ops in included.items()}
        durations = [v['duration_ns'] for v in values.values()]
        result.append(dict(**descriptors[name], total_ns=sum(durations), mean_ns=sum(durations)/len(durations),
            max_ns=max(durations), min_ns=min(durations), count=sum(v['count'] for v in values.values()),
            rank_count=len(values), rank_values=values))
    result.sort(key=lambda r: (-r['total_ns'],identity(r)))
    total, cumulative = sum(r['total_ns'] for r in result), 0
    for row in result:
        cumulative += row['total_ns']
        row['share_pct'] = 100*row['total_ns']/total if total else None
        row['cumulative_share_pct'] = 100*cumulative/total if total else None
    return dict(step_count=len(groups), rank_ids=list(included), excluded_ranks=excluded, operators=result,
                layer=layer,layer_divisor=divisor)


def export_rank_operators(directory, data, overview):
    from .multi_rank import write_json, write_csv
    directory = Path(directory)
    data['statistics'] = {scope: operator_statistics(data,overview,scope) for scope in ('model','main','draft')}
    write_json(directory/'rank_operators.json',data)
    rows = [dict(scope=scope, **row) for scope, block in data['statistics'].items() for row in block['operators']]
    write_csv(directory/'rank_operator_statistics.csv',rows,['scope','name','total_ns','mean_ns','max_ns','min_ns','count','rank_count','share_pct','cumulative_share_pct','rank_values'])
    layer_rows = []
    for scope in ('model','main','draft'):
        choices = ['average','outside']+[d['id'] for d in data.get('layers',{}).get('definitions',[]) if scope=='model' or d['scope']==scope]
        for layer in choices:
            block = operator_statistics(data,overview,scope,layer=layer)
            layer_rows.extend(dict(scope=scope,layer=layer,layer_divisor=block['layer_divisor'],**row) for row in block['operators'])
    write_csv(directory/'rank_operator_layer_statistics.csv',layer_rows,['scope','layer','layer_divisor','name','total_ns','mean_ns','max_ns','min_ns','count','rank_count','share_pct','cumulative_share_pct','rank_values'])


def refresh_operators(directory):
    from .attribution import build_associations
    from .runtime_evidence import attach_runtime_evidence
    from .io import load_trace
    from .multi_rank import file_info, write_json
    from .workload_html import render_report
    directory = Path(directory).resolve()
    manifest = json.loads((directory/'input_manifest.json').read_text(encoding='utf-8'))
    report = json.loads((directory/'report_data.json').read_text(encoding='utf-8'))
    overview, reports, sources = report['rank_overview'], {}, []
    for item in manifest['ranks']:
        rank, profile = item['rank_id'], Path(item['profile'])
        if not (profile/'kernel_details.csv').is_file():
            continue
        print('Reading full trace and kernel CSV for operator rank '+rank+'...',flush=True)
        source = {name:file_info(profile/name) for name in ('trace_view.json','kernel_details.csv')}
        prior = json.loads((directory/'ranks'/rank/'source_manifest.json').read_text(encoding='utf-8'))
        if source['trace_view.json']['sha256'] != prior['trace']['sha256']:
            raise ValueError('Raw trace differs from reviewed alignment')
        from .trace_index import TraceIndex, cache_path
        with TraceIndex(profile/'trace_view.json',cache_path(profile/'trace_view.json',directory.parent/'.profiling-cache')) as events:
            model = build_associations(events,'rank'+rank)
            runtime = manifest.get('runtime')
            if runtime:
                attach_runtime_evidence(model,events,runtime['root'],runtime['script'],runtime['config'])
            operators = build_operator_report(events,model,profile/'kernel_details.csv',manifest.get('communication_config'))
        build_rank_operators({rank:operators},overview)
        for name, info in source.items():
            if file_info(profile/name) != info:
                raise ValueError('Raw operator input changed during analysis')
        path = directory/'ranks'/rank/'operator_data.json'
        write_json(path,operators)
        sources.append(dict(rank_id=rank,inputs=source,operator_data=file_info(path)))
        reports[rank] = operators
        print('Rank '+rank+': '+str(len(operators['samples']))+' operator samples',flush=True)
        del events, model
        gc.collect()
    data = build_rank_operators(reports,overview)
    data['sources'] = sources
    export_rank_operators(directory,data,overview)
    report['rank_operators'] = data
    report['assets']['operator_statistics_csv'] = 'rank_operator_statistics.csv'
    report['assets']['operator_layer_statistics_csv'] = 'rank_operator_layer_statistics.csv'
    staged, html = directory/'report_data.operators.new.json', directory/'workload_report.operators.new.html'
    try:
        write_json(staged,report)
        render_report(report,html)
        staged.replace(directory/'report_data.json')
        html.replace(directory/'workload_report.html')
    finally:
        staged.unlink(missing_ok=True)
        html.unlink(missing_ok=True)
    validation = dict(passed=True,raw_inputs_unchanged=True,operator_rank_count=len(reports),
        layer_count=len(data['layers']['definitions']),layer_sample_count=len(data['layers']['samples']),
        scopes={scope:dict(step_count=s['step_count'],rank_count=len(s['rank_ids']),operator_count=len(s['operators'])) for scope,s in data['statistics'].items()})
    write_json(directory/'operator_validation.json',validation)
    from .summary import write_summary
    write_summary(report,directory/'summary.json')
    return validation


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',required=True)
    print(json.dumps(refresh_operators(parser.parse_args().report),ensure_ascii=False))
