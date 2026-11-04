"""Raw profiling -> local steps -> cross-rank join -> selection -> statistics."""
import csv
import gc
import hashlib
import json
import re
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .attribution import build_associations
from .io import load_trace
from .rank_timing import build_timing_report
from .rank_overview import build_rank_overview
from .step_alignment import extract_step_records, align_steps
from .step_selection import select_steps
from .trace_index import TraceIndex, cache_path


def write_json(path, data):
    with Path(path).open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'), default=str)


def file_info(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return dict(path=str(path.resolve()), size_bytes=path.stat().st_size, sha256=digest.hexdigest())


def snapshot_metadata(path):
    """Read the metadata prefix of an already hash-verified saved snapshot."""
    from .json_stream import JsonStream
    with Path(path).open(encoding='utf-8') as handle:
        stream=JsonStream(handle,parse_float=float)
        stream.take('{')
        while stream.peek() != '}':
            key,_=stream.value();stream.take(':')
            if key == 'metadata':
                return stream.value()[0]
            stream.skip()
            if stream.peek() == '}':break
            stream.take(',')
    raise ValueError('Saved snapshot lacks metadata')


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items() if key in fields})


def load_manifest(path, output, *, allow_existing=False):
    path, output = Path(path).resolve(), Path(output).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('run_id'), str) or not manifest['run_id']:
        raise ValueError('Manifest needs schema_version=1 and run_id')
    ranks = manifest.get('ranks')
    if not isinstance(ranks, list) or len(ranks) < 2:
        raise ValueError('Multi-rank analysis requires at least two rank inputs')
    rank_ids, inputs = set(), {path}
    profiles = set()
    for item in ranks:
        rank = item.get('rank_id')
        if not isinstance(rank, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', rank) or rank in rank_ids:
            raise ValueError('Invalid or repeated physical rank_id')
        rank_ids.add(rank)
        profile = (path.parent / item['profile']).resolve()
        if profile in profiles or not (profile/'trace_view.json').is_file():
            raise ValueError('Repeated profile or missing trace_view.json')
        profiles.add(profile)
        inputs.add(profile)
        item['profile'] = str(profile)
        if type(item.get('clock_offset_ns', 0)) is not int:
            raise ValueError('Clock offsets must be integer nanoseconds')
    reference = manifest.get('reference_rank', ranks[0]['rank_id'])
    if reference not in rank_ids:
        raise ValueError('Reference rank is not in selected rank inputs')
    manifest['reference_rank'] = reference
    if type(manifest.get('reference_details', True)) is not bool:
        raise ValueError('reference_details must be a boolean')
    if type(manifest.get('workers', 2)) is not int or manifest.get('workers', 2) < 1:
        raise ValueError('workers must be a positive integer')
    for option in ('export_timeline', 'export_association_details', 'export_detail_csv'):
        if type(manifest.get(option, True)) is not bool:
            raise ValueError(option + ' must be a boolean')
    if type(manifest.get('timestamp_candidates', False)) is not bool:
        raise ValueError('timestamp_candidates must be a boolean')
    if manifest.get('timestamp_candidates') or manifest.get('sync_tolerance_ns') is not None:
        raise ValueError('Endpoint-window matching has been removed; remove timestamp_candidates/sync_tolerance_ns')
    if manifest.get('hardware_config'):
        manifest['hardware_config'] = str((path.parent / manifest['hardware_config']).resolve())
        inputs.add(Path(manifest['hardware_config']))
    for key in ('test_conditions', 'model_config'):
        if manifest.get(key):
            manifest[key] = str((path.parent / manifest[key]).resolve())
            inputs.add(Path(manifest[key]))
    from .test_conditions import load_test_conditions
    manifest['resolved_test_conditions'] = load_test_conditions(manifest.get('test_conditions'), manifest.get('model_config'))
    if manifest.get('alignment_mapping'):
        manifest['alignment_mapping'] = str((path.parent / manifest['alignment_mapping']).resolve())
        inputs.add(Path(manifest['alignment_mapping']))
    runtime = manifest.get('runtime')
    if runtime:
        for key in ('root', 'script', 'config'):
            runtime[key] = str((path.parent / runtime[key]).resolve())
            inputs.add(Path(runtime[key]))
        for key in ('script', 'config'):
            p = Path(runtime[key])
            if not p.is_file() or Path(runtime['root']) not in p.parents:
                raise ValueError('Runtime script/config must exist under runtime root')
    if manifest.get('communication_config'):
        manifest['communication_config'] = str((path.parent / manifest['communication_config']).resolve())
        inputs.add(Path(manifest['communication_config']))
    clock = manifest.get('clock_mapping', {})
    if clock and (clock.get('status') != 'validated' or not clock.get('description') or not clock.get('domain')):
        raise ValueError('Clock mapping needs validated status, shared domain and calibration description')
    for source in inputs:
        if source == output or source in output.parents or output in source.parents:
            raise ValueError('Output must be separate from all input files and directories')
    if output.exists() and (not output.is_dir() or (not allow_existing and any(output.iterdir()))):
        raise ValueError('Output must be absent or empty')
    return manifest


def _rank_snapshot(item, manifest, output, sync_context=None,cache_dir=None):
    started = time.perf_counter()
    profile=Path(item['profile'])
    destination=cache_path(profile/'trace_view.json',cache_dir or Path(output).parent/'.profiling-cache').resolve()
    if Path(output).resolve() in destination.parents:
        raise ValueError('Trace cache must be separate from analysis output')
    with TraceIndex(profile/'trace_view.json',destination) as events:
        result = _rank_snapshot_events(item,manifest,output,sync_context,events)
    write_json(Path(output)/'ranks'/item['rank_id']/'performance.json',
               dict(total_seconds=time.perf_counter()-started, index_reused=events.reused))
    return result


def _rank_job(item, manifest, output, sync_context, cache_dir):
    """Worker writes its own artifacts; never pickle large reports back to parent."""
    _rank_snapshot(item, manifest, output, sync_context, cache_dir)
    return item['rank_id']


def _rank_snapshot_events(item, manifest, output, sync_context, events):
    rank, profile = item['rank_id'], Path(item['profile'])
    for source_file in (sync_context or {}).get('source_files', []):
        if file_info(source_file['path'])['sha256'] != source_file['sha256']:
            raise ValueError('Synchronization source/clock metadata changed before analysis')
    metadata_files = list(profile.parent.glob('profiler_info_*.json'))
    capture = {}
    if len(metadata_files) == 1:
        capture = json.loads(metadata_files[0].read_text(encoding='utf-8-sig'))
        if str(capture.get('rank_id')) != rank:
            raise ValueError('Physical rank_id disagrees with profiler_info: '+rank)
    elif len(metadata_files) > 1:
        raise ValueError('Ambiguous profiler_info metadata: '+rank)
    parallel = {}
    metadata_path = profile.parent/'profiler_metadata.json'
    if metadata_path.exists():
        parallel = json.loads(metadata_path.read_text(encoding='utf-8-sig')).get('parallel_group_info', {})
        for group in parallel.values():
            if group.get('group_name') == 'dp':
                if str(group['global_ranks'][group['group_rank']]) != rank:
                    raise ValueError('Physical rank_id disagrees with DP group metadata: '+rank)
    source = (dict(events.metadata['source']) if isinstance(events, TraceIndex)
              else file_info(profile/'trace_view.json'))
    model = build_associations(events, 'rank'+rank)
    if manifest.get('runtime'):
        from .runtime_evidence import attach_runtime_evidence
        runtime = manifest['runtime']
        attach_runtime_evidence(model, events, runtime['root'], runtime['script'], runtime['config'])
    from .analysis_context import AnalysisContext
    context = AnalysisContext(events, model, manifest.get('communication_config'))
    has_kernels = (profile/'kernel_details.csv').is_file()
    timing = build_timing_report(events, model, manifest.get('communication_config'),
                                 _context=context, include_drilldown=not has_kernels)
    timing['model_config'] = model.get('runtime_evidence', {}).get('model_fields', {})
    timing['runtime_derived_config'] = model.get('runtime_evidence', {}).get('derived_config', {})
    from .test_conditions import attach_test_conditions
    attach_test_conditions(timing, manifest.get('resolved_test_conditions'))
    if manifest.get('batch_size') is not None:
        bs = manifest['batch_size']
        if type(bs) is not int or bs <= 0:
            raise ValueError('batch_size must be a positive integer')
        timing['metadata']['batch_size'] = dict(value=bs, status='assumed', source='用户确认的分析假设')
    record = extract_step_records(events, model, timing, field_contract=manifest.get('alignment_fields'),
                                  offset_ns=item.get('clock_offset_ns', 0), sync_context=sync_context)
    directory = output/'ranks'/rank
    directory.mkdir(parents=True)
    resource_path = directory/'resource_data.json'
    if has_kernels:
        from .rank_resources import build_resource_report
        from .resource_estimates import load_hardware
        print('Building resource samples for rank '+rank+'...', flush=True)
        kernel_source = file_info(profile/'kernel_details.csv')
        resource = build_resource_report(events, model, profile/'kernel_details.csv',
                                        load_hardware(manifest.get('hardware_config')),
                                        manifest.get('communication_config'), _context=context)
        timing['drilldown'] = resource['drilldown']
        # Attach task coverage to the shared drilldown before persisting either view.
        timing['supplementary'] = context.supplementary(profile, rank)
        write_json(resource_path, resource)
        write_json(directory/'operator_data.json',dict(schema_version=2,grouping='name_shape_dtype_format',metadata=resource['metadata'],
                   steps=resource['steps'],samples=resource['operator_samples'],layers=resource['operator_layers']))
        del resource
        if file_info(profile/'kernel_details.csv') != kernel_source:
            raise ValueError('Kernel CSV changed during resource analysis')
    from .supplementary import export as export_supplementary
    timing['supplementary'] = context.supplementary(profile, rank)
    export_supplementary(timing['supplementary'], directory)
    write_json(directory/'step_attribution.json', model)
    write_json(directory/'timing_data.json', timing)
    write_json(directory/'alignment_records.json', record)
    provenance = dict(rank_id=rank, trace=source, canonical_trace_digest=model['trace_digest'],
                      capture=capture, parallel_groups=parallel,
                      files={name: file_info(directory/name) for name in ('step_attribution.json', 'timing_data.json', 'alignment_records.json', 'supplementary_data.json')})
    if resource_path.exists():
        provenance['kernel_csv'] = kernel_source
        provenance['files']['resource_data.json'] = file_info(resource_path)
        provenance['files']['operator_data.json'] = file_info(directory/'operator_data.json')
    write_json(directory/'source_manifest.json', provenance)
    if (rank == manifest['reference_rank'] and manifest.get('reference_details', True)
            and (profile/'kernel_details.csv').is_file()):
        from .workload_report import analyze as analyze_reference
        from .resource_estimates import load_hardware
        print('Building full reference-rank workload details...', flush=True)
        analyze_reference(profile, output/'reference', events, model,
                          hardware=load_hardware(manifest.get('hardware_config')),
                          communication_config=manifest.get('communication_config'),
                          batch_size=manifest.get('batch_size'), test_conditions=manifest.get('resolved_test_conditions'),
                          _context=context, **{key: manifest.get(key, True) for key in
                              ('export_timeline', 'export_association_details', 'export_detail_csv')})
    if has_kernels and file_info(profile/'kernel_details.csv') != kernel_source:
        raise ValueError('Kernel CSV changed during rank analysis')
    return timing, record, provenance


def compose_report(reference, reports, overview, *, asset_prefix=''):
    """Add multi-rank context without dropping reference-rank report sections."""
    rank = overview['reference_rank']
    if (reference['metadata']['trace_digest'] != reports[rank]['metadata']['trace_digest']
            or reference['metadata']['config_hash'] != reports[rank]['metadata']['config_hash']
            or {s['step_id'] for s in reference['steps']} != {s['step_id'] for s in reports[rank]['steps']}):
        raise ValueError('Reference detail report does not match the rank timing input')
    data = dict(reference)
    data['assets'] = {key: asset_prefix+value for key, value in reference.get('assets', {}).items()}
    data['assets'].update(data_json='report_data.json', alignment_json='step_alignment.json',
                          selection_csv='step_selection.csv', statistics_csv='rank_statistics.csv',
                          trends_csv='rank_trends.csv')
    data['rank_overview'] = overview
    data['supplementary_reports'] = [r['supplementary'] for r in reports.values() if r.get('supplementary')]
    from .report_structure import fallback_drilldown
    data['rank_timing_reports'] = [dict(rank_id=rank, steps=r['steps'], views=r['views'],
                                       drilldown=r.get('drilldown') or fallback_drilldown(r)) for rank, r in reports.items()]
    return data


def load_confirmed_mapping(path, reports, run_id):
    """Bind human-reviewed step correspondences to this exact set of traces."""
    mapping = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    digests = {rank: report['metadata']['trace_digest'] for rank, report in reports.items()}
    if mapping.get('run_id') != run_id or mapping.get('trace_digests') != digests:
        raise ValueError('Reviewed mapping run or trace digests differ from the current inputs')
    return mapping


def export_alignment(output, alignment, selection, overview):
    """Write join, selection and statistics from the same in-memory result."""
    output = Path(output)
    write_json(output/'step_alignment.json', alignment)
    write_json(output/'step_selection.json', selection)
    write_csv(output/'step_alignment.csv', alignment['groups'], ['aligned_step_id', 'reference_step_id', 'status', 'match_method', 'rank_steps', 'reasons'])
    write_csv(output/'step_selection.csv', selection['rows'], ['aligned_step_id', 'reference_step_id', 'alignment_status', 'rank_steps', 'included', 'exclusion_reasons', 'waived_exclusion_reasons'])
    write_json(output/'rank_overview.json', overview)
    stats = [dict(scope=scope, metric=metric, **values['table'], rank_totals=values['rank_totals'])
             for scope, metrics in overview['statistics'].items() for metric, values in metrics.items()]
    write_csv(output/'rank_statistics.csv', stats, ['scope', 'metric', 'total', 'mean', 'max', 'min', 'count', 'rank_totals'])
    trend = [dict(scope=scope, metric=metric, **point) for scope, metrics in overview['statistics'].items()
             for metric, values in metrics.items() for point in values['trend']]
    write_csv(output/'rank_trends.csv', trend, ['scope', 'metric', 'aligned_step_id', 'step_id', 'mean', 'max', 'min', 'count', 'rank_values'])


def analyze(manifest_path, output, *, cache_dir=None, workers=None, resume=False,
            export_timeline=None, export_association_details=None, export_detail_csv=None):
    started = time.perf_counter()
    manifest = load_manifest(manifest_path, output, allow_existing=resume)
    if workers is not None:
        if type(workers) is not int or workers < 1:
            raise ValueError('workers must be a positive integer')
        manifest['workers'] = workers
    workers = min(manifest.get('workers', 2), len(manifest['ranks']))
    for key, value in (('export_timeline', export_timeline),
                       ('export_association_details', export_association_details), ('export_detail_csv', export_detail_csv)):
        if value is not None:
            if type(value) is not bool:
                raise ValueError(key + ' must be a boolean')
            manifest[key] = value
    output = Path(output).resolve()
    if resume:
        saved = output/'input_manifest.json'
        if not saved.is_file() or json.loads(saved.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Resume requires exactly the same resolved manifest and options')
        # Resume only the aggregate/export stage. Every rank must already have
        # a complete, hash-checked snapshot; never mix partial/new rank analyses.
        from .supplementary import verify_sources
        from .communication_rules import load_config
        config_hash = load_config(manifest.get('communication_config')).config_hash
        for item in manifest['ranks']:
            directory=output/'ranks'/item['rank_id']
            provenance=json.loads((directory/'source_manifest.json').read_text(encoding='utf-8'))
            if Path(provenance['trace']['path']).resolve() != Path(item['profile'])/'trace_view.json':
                raise ValueError('Resume rank source does not match manifest')
            for source in [provenance['trace'], *([provenance['kernel_csv']] if provenance.get('kernel_csv') else []), *provenance['files'].values()]:
                if file_info(source['path']) != source:
                    raise ValueError('Resume input/artifact changed: '+source['path'])
            if (directory/'resource_data.json').exists():
                from .rank_resources import read_resource_projection
                resource=read_resource_projection(directory/'resource_data.json')
                if resource['metadata']['config_hash'] != config_hash:
                    raise ValueError('Resume communication configuration changed')
                hw=resource['hardware']
                if hw.get('source_path') and file_info(hw['source_path'])['sha256'] != hw.get('sha256'):
                    raise ValueError('Resume hardware configuration changed')
                del resource
            with (directory/'step_attribution.json').open(encoding='utf-8') as handle:
                model=json.load(handle)
            runtime=model.get('runtime_evidence', {})
            for source in [runtime.get('script', {}),runtime.get('model_config', {}),*runtime.get('sources', {}).values()]:
                if source.get('sha256') and file_info(source['path'])['sha256'] != source['sha256']:
                    raise ValueError('Resume runtime source changed: '+source['path'])
            del model
            with (directory/'supplementary_data.json').open(encoding='utf-8') as handle:
                verify_sources(json.load(handle))
            if snapshot_metadata(directory/'timing_data.json').get('config_hash') != config_hash:
                raise ValueError('Resume communication configuration changed')
        print('Verified all saved rank snapshots; resuming aggregate/export only...', flush=True)
    cache = Path(cache_dir).resolve() if cache_dir is not None else output.parent/'.profiling-cache'
    if cache==output or output in cache.parents:
        raise ValueError('Trace cache must be separate from analysis output')
    for item in manifest['ranks']:
        profile=Path(item['profile']).resolve()
        if cache==profile or profile in cache.parents:
            raise ValueError('Trace cache must be outside every raw rank input')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'input_manifest.json', manifest)
    reports, records, sources = {}, {}, []
    try:
        from .sync_alignment import synchronization_contexts
        sync_contexts = synchronization_contexts(manifest)
        write_json(output/'synchronization_contexts.json', sync_contexts)
        if workers > 1 and not resume:
            print(f'Analyzing ranks with {workers} worker processes...', flush=True)
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(_rank_job, item, manifest, output, sync_contexts[item['rank_id']], cache_dir)
                           for item in manifest['ranks']]
                try:
                    for future in as_completed(futures):
                        print('Rank '+future.result()+' completed', flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        for item in manifest['ranks']:
            rank = item['rank_id']
            if workers == 1 and not resume:
                print('Analyzing rank '+rank+' from full raw trace...', flush=True)
                timing, record, source = _rank_snapshot(item, manifest, output, sync_contexts[rank],cache_dir)
            else:
                directory = output/'ranks'/rank
                timing, record, source = [json.loads((directory/name).read_text(encoding='utf-8'))
                    for name in ('timing_data.json', 'alignment_records.json', 'source_manifest.json')]
            reports[rank], records[rank] = timing, record
            sources.append(source)
            print(f"Rank {rank}: {len(timing['steps'])} steps, {sum(len(s['anchors']) for s in record['steps'])} linked synchronization calls", flush=True)
            gc.collect()
        trace_hashes = [source['trace']['sha256'] for source in sources]
        if len(set(trace_hashes)) != len(trace_hashes):
            raise ValueError('The same raw trace was supplied for multiple ranks')
        capture_configs = [json.dumps(source['capture'].get('config'), sort_keys=True) for source in sources if source['capture']]
        if len(set(capture_configs)) > 1:
            raise ValueError('Capture configurations differ between ranks')
        mapping = (load_confirmed_mapping(manifest['alignment_mapping'], reports, manifest['run_id'])
                   if manifest.get('alignment_mapping') else None)
        alignment = align_steps(records, manifest['reference_rank'], confirmed_mapping=mapping)
        if mapping is not None:
            write_json(output/'confirmed_mapping.json', mapping)
        alignment['run_id'] = manifest['run_id']
        alignment['trace_digests'] = {rank: report['metadata']['trace_digest'] for rank, report in reports.items()}
        selection = select_steps(alignment, records, common_stop_ns=manifest.get('common_stop_ns'),
                                 clock_validated=bool(manifest.get('clock_mapping')),
                                 include_collection_teardown_steps=manifest.get('include_collection_teardown_steps'))
        overview = build_rank_overview(reports, alignment, manifest['reference_rank'], selection)
        configured_groups = [g['global_ranks'] for source in sources for g in source['parallel_groups'].values() if g.get('group_name') == 'dp']
        if configured_groups:
            if any(g != configured_groups[0] for g in configured_groups):
                raise ValueError('Ranks belong to different DP groups')
            overview['expected_rank_count'] = len(configured_groups[0])
        export_alignment(output, alignment, selection, overview)
        from .workload_html import render_report
        detail_path = output/'reference'/'report_data.json'
        reference = (json.loads(detail_path.read_text(encoding='utf-8')) if detail_path.exists()
                     else reports[manifest['reference_rank']])
        data = compose_report(reference, reports, overview, asset_prefix='reference/' if detail_path.exists() else '')
        data['assets']['summary_json']='summary.json'
        from .rank_resources import build_rank_resources, export_rank_resources, read_resource_projection
        resource_reports = {rank: read_resource_projection(output/'ranks'/rank/'resource_data.json')
                            for rank in reports if (output/'ranks'/rank/'resource_data.json').exists()}
        data['rank_resources'] = build_rank_resources(resource_reports, overview)
        export_rank_resources(output, data['rank_resources'], overview)
        data['assets'].update(resource_statistics_csv='rank_resource_statistics.csv', resource_trends_csv='rank_resource_trends.csv')
        del resource_reports
        from .rank_operators import build_rank_operators, export_rank_operators
        operator_reports = {rank:json.loads((output/'ranks'/rank/'operator_data.json').read_text(encoding='utf-8'))
                            for rank in reports if (output/'ranks'/rank/'operator_data.json').exists()}
        data['rank_operators'] = build_rank_operators(operator_reports,overview)
        export_rank_operators(output,data['rank_operators'],overview)
        data['assets']['operator_statistics_csv'] = 'rank_operator_statistics.csv'
        data['assets']['operator_layer_statistics_csv'] = 'rank_operator_layer_statistics.csv'
        del operator_reports
        data['sources'] = dict(reference.get('sources', {}), run_id=manifest['run_id'], ranks=sources)
        data['assets']['test_conditions_json'] = 'test_conditions.json'
        data['assets']['supplementary_json'] = 'supplementary_data.json'
        write_json(output/'supplementary_data.json', dict(schema_version=1, ranks=data['supplementary_reports']))
        write_json(output/'test_conditions.json', data['test_conditions'])
        write_json(output/'report_data.json', data)
        from .summary import write_summary
        write_summary(data,output/'summary.json')
        render_report(data, output/'workload_report.html')
        validation = dict(passed=True, raw_inputs_unchanged=True, rank_count=len(reports),
                          rank_step_counts={rank: len(r['steps']) for rank, r in reports.items()},
                          alignment_status_counts=alignment['status_counts'], selected_step_count=selection['selected_step_count'],
                          formal_statistics_available=selection['selected_step_count'] > 0,
                          reference_details_available=detail_path.exists(),
                          resource_rank_count=len(data['rank_resources']['available_rank_ids']),
                          operator_rank_count=len(data['rank_operators']['available_rank_ids']),
                          resumed_aggregation=resume,
                          measurement_scope=selection['measurement_scope'], scope='multi-rank timing, resources and operator Pareto; signatures and timelines remain reference-rank local')
        # Verify original bytes again; parsing must never mutate raw inputs.
        for source in sources:
            if file_info(source['trace']['path'])['sha256'] != source['trace']['sha256']:
                raise ValueError('Raw trace changed during analysis')
        from .supplementary import verify_sources
        for bundle in data['supplementary_reports']:
            verify_sources(bundle)
        for context in sync_contexts.values():
            for source_file in context.get('source_files', []):
                if file_info(source_file['path'])['sha256'] != source_file['sha256']:
                    raise ValueError('Synchronization source/clock metadata changed during analysis')
        write_json(output/'validation.json', validation)
        write_json(output/'performance.json', dict(total_seconds=time.perf_counter()-started, workers=workers,
            ranks={item['rank_id']: json.loads((output/'ranks'/item['rank_id']/'performance.json').read_text(encoding='utf-8'))
                   for item in manifest['ranks']}))
        return validation
    except Exception as error:
        write_json(output/'validation.json', dict(passed=False, error=str(error)))
        raise
