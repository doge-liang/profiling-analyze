"""Resource samples over canonical members, joined by the timing step selection."""
from collections import defaultdict
from copy import deepcopy
import math
import json

from .resource_estimates import ResourceEstimator
from .workload_data import (
    _EvidenceCatalog, _counter_summary, _estimate_summary, _jsonable,
)


def build_resource_report(events, model, kernel_path, hardware, communication_config=None, *, _context=None):
    """Reuse full CSV matching and resource formulas without building operator views."""
    from .analysis_context import prepare
    context = prepare(events, model, communication_config, _context)
    steps, device_events, forwards = context.tables
    config, rows = context.config, context.rows
    catalog = _EvidenceCatalog()
    estimator = context.estimator if context.estimator is not None else ResourceEstimator(model, hardware)
    kernels = context.kernels(kernel_path, hardware, catalog, estimator)
    by_step, by_event = context.by_step, {}
    for kernel in kernels:
        if kernel['status'] == 'matched':
            by_event[kernel['source_event_id']] = kernel
    views = []
    ordered = context.ordered
    from .rank_operators import operator_samples
    operator_rows = operator_samples(rows, kernels, ordered)
    operator_layers = context.layers(kernels)
    drilldown = context.drilldown(kernels, hardware, catalog)
    for sid in ordered:
        for scope in ('model', 'main', 'draft'):
            selected = [r for r in by_step[sid] if r['scope'] in (('main', 'draft') if scope == 'model' else (scope,))]
            expected = [r for r in selected if r['operator']]
            records = [by_event[r['source_event_id']] for r in expected if r['source_event_id'] in by_event]
            denominator = context.timing_rows()[sid]['scopes'][scope]['span_ns']
            views.append(dict(selection=sid, scope=scope, denominator_ns=denominator,
                              resources=dict(counters=_counter_summary(records, catalog),
                                  estimates=_estimate_summary(records, expected, denominator, hardware, catalog))))
    return _jsonable(dict(schema_version=1,
        metadata=dict(rank_id=model['rank_id'], trace_digest=model['trace_digest'], config_hash=config.config_hash),
        hardware=deepcopy(hardware), steps=[dict(step_id=sid) for sid in ordered], views=views, operator_samples=operator_rows, operator_layers=operator_layers, drilldown=drilldown,
        audit=dict(evidence_sets=catalog.evidence_sets, estimator_sources=catalog.estimator_sources,
            kernel_matches=[{key: k.get(key) for key in ('kernel_id', 'source_event_id', 'status')} for k in kernels],
            matching_policy='full CSV; same canonical membership and matching rules as workload_data.build_report')))


def resource_definitions():
    definitions = []
    for field, resource, label in (
        ('aic_mac_time(us)', 'Cube', 'MAC 原始计数器'),
        ('aic_mte2_time(us)', 'HBM', 'AIC MTE2 原始计数器'),
        ('aic_mte3_time(us)', 'HBM', 'AIC MTE3 原始计数器'),
        ('aiv_mte2_time(us)', 'HBM', 'AIV MTE2 原始计数器'),
        ('aiv_mte3_time(us)', 'HBM', 'AIV MTE3 原始计数器'),
        ('aiv_vec_time(us)', 'Vector', 'Vector 原始计数器'),
    ):
        definitions.append(dict(key=field, resource=resource, label=label, source='measured',
            unit='ms', divisor=1000, aggregation='sum',
            description='CSV 原值求和，仅描述已匹配记录；MTE 不等于 HBM 总线流量，计数器求和不等于设备墙钟耗时或整卡利用率。'))
    for key, resource, label, unit, divisor, aggregation, description in (
        ('actual_hbm_bandwidth_bytes_s', 'HBM', '实测 HBM 带宽', 'GB/s', 1e9, 'weighted', '未采集可换算的实测 HBM 总线流量。'),
        ('network_bandwidth_bytes_s', '互联', '实测互联带宽', 'GB/s', 1e9, 'weighted', '未采集通信字节，通信时间覆盖不代替带宽。'),
        ('flops', 'Cube', '计算量', 'TFLOP', 1e12, 'sum', '仅已支持矩阵规则的计算量，未知算子不补零。'),
        ('compute_estimate_pct', 'Cube', '相对峰值算力比例', '%', 1, 'weighted', '先累计各 step 的峰值归一化计算时间和设备侧执行耗时，再相除；不是实测利用率或 MFU。'),
        ('logical_read_bytes', 'HBM', '逻辑读取量', 'GB', 1e9, 'sum', '已支持算子的逻辑外部输入读取量，不是 HBM 总线实测字节。'),
        ('logical_write_bytes', 'HBM', '逻辑写入量', 'GB', 1e9, 'sum', '已支持算子的逻辑外部输出写入量。'),
        ('logical_bandwidth_bytes_s', 'HBM', '逻辑带宽需求', 'GB/s', 1e9, 'weighted', '累计可同时估计读写的算子逻辑字节，除以累计设备侧执行耗时。'),
        ('logical_bandwidth_pct', 'HBM', '相对 HBM 规格比例', '%', 1, 'weighted', '逻辑带宽需求除以配置的 HBM 带宽，不是实测利用率。'),
        ('vector_estimate_pct', 'Vector', 'Vector 利用率估算', '%', 1, 'weighted', '缺少已核验的 Vector 工作量与峰值公式。'),
        ('io_bandwidth_pct', '互联', '互联带宽比例估算', '%', 1, 'weighted', '缺少通信字节，不由通信时间推算带宽。'),
    ):
        definitions.append(dict(key=key, resource=resource, label=label,
            source='measured' if key in ('actual_hbm_bandwidth_bytes_s', 'network_bandwidth_bytes_s') else 'estimated',
            unit=unit, divisor=divisor, aggregation=aggregation, description=description))
    return definitions


def compact_resource_views(report):
    """Keep values, weighting and coverage; full associations remain in the sidecar."""
    result = []
    for view in report['views']:
        if view['selection'] == 'overview':
            continue
        resources = view.get('resources', {})
        metrics = {}
        for definition in resource_definitions():
            key = definition['key']
            counter = resources.get('counters', {}).get(key)
            metric = ((counter or {}).get('metric', {}) if counter is not None else
                      resources.get('estimates', {}).get(key, view.get('metrics', {}).get(key, {})))
            metrics[key] = {k: deepcopy(metric[k]) for k in ('value', 'unit', 'denominator_ns', 'coverage', 'status') if k in metric}
            metrics[key].setdefault('value', None)
            value = metrics[key]['value']
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError('Resource values must be finite nonnegative numbers or null')
        result.append(dict(step_id=view['selection'], scope=view['scope'], metrics=metrics))
    return result


def read_resource_projection(path):
    """Release rank-local drilldowns/audit before loading the next rank.

    Aggregation needs only resource views and identity; retaining all eight
    copies of layer/operator drilldowns can exhaust memory on real captures.
    """
    with open(path, encoding='utf-8') as handle:
        report = json.load(handle)
    return {key: report[key] for key in ('metadata', 'hardware', 'steps', 'views')}


def build_rank_resources(reports, overview):
    sources = {s['rank_id']: s for s in overview['sources']}
    samples, hardware = [], {}
    for rank, report in reports.items():
        if rank not in sources or any(report['metadata'][k] != sources[rank][k] for k in ('trace_digest', 'config_hash')):
            raise ValueError('Resource input does not match the aligned rank trace/configuration')
        expected = {g['rank_steps'][rank] for g in overview['aligned_steps'] if rank in g['rank_steps']}
        if not expected <= {s['step_id'] for s in report['steps']}:
            raise ValueError('Resource input lacks mapped canonical steps')
        for sample in compact_resource_views(report):
            samples.append(dict(rank_id=rank, **sample))
        hardware[rank] = deepcopy(report['hardware'])
    return dict(schema_version=1, rank_ids=overview['rank_ids'], available_rank_ids=list(reports),
                definitions=resource_definitions(), samples=samples, hardware=hardware,
                selection_policy='same confirmed and eligible step groups as rank_overview; missing values remain null')


def resource_statistics(data, overview):
    def summarize(values):
        valid = [v for v in values if v is not None]
        return dict(count=len(valid), total=sum(valid) if valid else None,
                    mean=sum(valid)/len(valid) if valid else None,
                    max=max(valid) if valid else None, min=min(valid) if valid else None)
    groups = [g for g in overview['aligned_steps'] if not g['excluded_from_overview']]
    index = {(s['rank_id'], s['step_id'], s['scope']): s['metrics'] for s in data['samples']}
    result = {}
    for scope in ('model', 'main', 'draft'):
        result[scope] = {}
        for definition in data['definitions']:
            key, trend, totals = definition['key'], [], {}
            for group in groups:
                values = {rank: index.get((rank, group['rank_steps'].get(rank), scope), {}).get(key, {}).get('value')
                          for rank in data['rank_ids']}
                summary = summarize(values.values())
                if definition['aggregation'] != 'sum':
                    summary['total'] = None
                trend.append(dict(step_id=group['step_id'], rank_values=values, **summary))
            for rank in data['rank_ids']:
                metrics = [index.get((rank, g['rank_steps'].get(rank), scope), {}).get(key, {}) for g in groups]
                if not metrics or any(m.get('value') is None for m in metrics):
                    totals[rank] = None
                elif definition['aggregation'] == 'sum':
                    totals[rank] = sum(m['value'] for m in metrics)
                elif any(not m.get('denominator_ns') or m['denominator_ns'] <= 0 for m in metrics):
                    totals[rank] = None
                else:
                    totals[rank] = sum(m['value']*m['denominator_ns'] for m in metrics)/sum(m['denominator_ns'] for m in metrics)
            table = summarize(totals.values())
            if definition['aggregation'] != 'sum':
                table['total'] = None
            result[scope][key] = dict(table=table, rank_values=totals, trend=trend)
    return result


def export_rank_resources(output, data, overview):
    from pathlib import Path
    from .multi_rank import write_csv, write_json
    output = Path(output)
    data['statistics'] = resource_statistics(data, overview)
    write_json(output/'rank_resources.json', data)
    definitions = {d['key']: d for d in data['definitions']}
    tables, trends = [], []
    for scope, metrics in data['statistics'].items():
        for key, values in metrics.items():
            definition = definitions[key]
            base = dict(scope=scope, metric=key, source=definition['source'], unit=definition['unit'])
            def display(row):
                return {k: row[k]/definition['divisor'] if row[k] is not None else None for k in ('total', 'mean', 'max', 'min')}
            tables.append(dict(**base, **display(values['table']), count=values['table']['count']))
            for point in values['trend']:
                trends.append(dict(**base, step_id=point['step_id'], **display(point), count=point['count']))
    fields = ['scope', 'metric', 'source', 'unit', 'total', 'mean', 'max', 'min', 'count']
    write_csv(output/'rank_resource_statistics.csv', tables, fields)
    write_csv(output/'rank_resource_trends.csv', trends, ['step_id', *fields])


def refresh_resources(directory):
    """Recompute resources from every original trace/CSV; preserve reviewed joins."""
    import gc
    import json
    from pathlib import Path
    from .attribution import build_associations
    from .io import load_trace
    from .multi_rank import file_info, write_json
    from .runtime_evidence import attach_runtime_evidence
    from .workload_html import render_report

    directory = Path(directory).resolve()
    manifest = json.loads((directory/'input_manifest.json').read_text(encoding='utf-8'))
    report = json.loads((directory/'report_data.json').read_text(encoding='utf-8'))
    overview = report['rank_overview']
    hardware = report['hardware']
    reports, sources = {}, []
    for item in manifest['ranks']:
        rank, profile = item['rank_id'], Path(item['profile'])
        print('Reading original trace and kernel CSV for rank '+rank+'...', flush=True)
        if not (profile/'kernel_details.csv').is_file():
            continue
        source = {name: file_info(profile/name) for name in ('trace_view.json', 'kernel_details.csv')}
        prior = json.loads((directory/'ranks'/rank/'source_manifest.json').read_text(encoding='utf-8'))
        if source['trace_view.json']['sha256'] != prior['trace']['sha256']:
            raise ValueError('Raw trace differs from the reviewed alignment input')
        from .trace_index import TraceIndex, cache_path
        with TraceIndex(profile/'trace_view.json',cache_path(profile/'trace_view.json',directory.parent/'.profiling-cache')) as events:
            model = build_associations(events, 'rank'+rank)
            runtime = manifest.get('runtime')
            if runtime:
                attach_runtime_evidence(model, events, runtime['root'], runtime['script'], runtime['config'])
            resource = build_resource_report(events, model, profile/'kernel_details.csv', hardware,
                                             manifest.get('communication_config'))
        # Validate identity before saving any new resource samples.
        build_rank_resources({rank: resource}, overview)
        for name, info in source.items():
            if file_info(profile/name) != info:
                raise ValueError('Raw resource input changed during analysis')
        path = directory/'ranks'/rank/'resource_data.json'
        write_json(path, resource)
        sources.append(dict(rank_id=rank, inputs=source, resource_data=file_info(path)))
        reports[rank] = dict(metadata=resource['metadata'], hardware=resource['hardware'], steps=resource['steps'],
                            views=[dict(selection=s['step_id'], scope=s['scope'], metrics=s['metrics'])
                                   for s in compact_resource_views(resource)])
        print('Rank '+rank+': '+str(len(resource['views']))+' resource samples', flush=True)
        del events, model, resource
        gc.collect()
    data = build_rank_resources(reports, overview)
    data['sources'] = sources
    export_rank_resources(directory, data, overview)
    report['rank_resources'] = data
    report['assets'].update(resource_statistics_csv='rank_resource_statistics.csv', resource_trends_csv='rank_resource_trends.csv')
    staged = directory/'report_data.resources.new.json'
    html = directory/'workload_report.resources.new.html'
    try:
        write_json(staged, report)
        render_report(report, html)
        staged.replace(directory/'report_data.json')
        html.replace(directory/'workload_report.html')
    finally:
        staged.unlink(missing_ok=True)
        html.unlink(missing_ok=True)
    validation = dict(passed=True, raw_inputs_unchanged=True, resource_rank_count=len(reports),
                      selected_step_count=sum(not g['excluded_from_overview'] for g in overview['aligned_steps']),
                      source='full original traces and kernel CSV; existing reviewed mapping preserved')
    write_json(directory/'resource_validation.json', validation)
    from .summary import write_summary
    write_summary(report,directory/'summary.json')
    return validation


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, help='Existing multi-rank report to refresh from original inputs')
    args = parser.parse_args()
    print(json.dumps(refresh_resources(args.report), ensure_ascii=False))
