"""Compact projections of existing report metrics; no independent time accounting."""
from copy import deepcopy
import json
from pathlib import Path
from .json_stream import JsonStream
from .capture_sources import compact as compact_capture_sources


def read_report(path):
    """Stream past raw audit/kernels; only retain fields used by the summary."""
    wanted={'schema_version','metadata','parameters','rank_overview','rank_operators','supplementary','supplementary_reports'}
    result={}
    def operator_projection(stream):
        # Exported overview statistics already contain exact common-cohort totals.
        # Avoid retaining every rank/step/layer sample merely to print a summary.
        value={};stream.take('{')
        if stream.peek()!='}':
            while True:
                key,_=stream.value();stream.take(':')
                if key in ('schema_version','grouping','rank_ids','available_rank_ids','statistics'):
                    value[key]=stream.value()[0]
                else:stream.skip()
                if stream.peek()=='}':break
                stream.take(',')
        stream.take('}')
        return value
    with Path(path).open(encoding='utf-8-sig') as handle:
        stream=JsonStream(handle,parse_float=float)
        stream.take('{')
        if stream.peek()!='}':
            while True:
                key,_=stream.value()
                if not isinstance(key,str):raise ValueError('Report key must be a string')
                stream.take(':')
                if key=='views':
                    stream.take('[');views=[]
                    if stream.peek()!=']':
                        while True:
                            value,_=stream.value()
                            if not isinstance(value,dict):raise ValueError('Report view must be an object')
                            if value.get('selection')=='overview':views.append(value)
                            if stream.peek()==']':break
                            stream.take(',')
                    stream.take(']');result[key]=views
                elif key=='rank_operators':
                    result[key]=operator_projection(stream)
                elif key in wanted:
                    result[key]=stream.value()[0]
                else:stream.skip()
                if stream.peek()=='}':break
                stream.take(',')
        stream.take('}')
        if stream.peek():raise ValueError('Trailing data after report')
    return result


def _sample(values, limit):
    values=list(values or [])
    return dict(count=len(values),sample=values[:limit],truncated=len(values)>limit)


def _metric(value, evidence_limit=8):
    result=deepcopy(value)
    # Keep formulas, units, denominators and missing-data status verbatim.
    if isinstance(result.get('evidence'),list):
        result['evidence_sample']=_sample(result.pop('evidence'),evidence_limit)
    coverage=result.get('coverage',{})
    for key in ('excluded_step_ids','missing_event_ids'):
        if isinstance(coverage.get(key),list):
            coverage[key+'_sample']=_sample(coverage.pop(key),evidence_limit)
    if isinstance(coverage.get('excluded_step_reasons'),dict):
        reasons=coverage.pop('excluded_step_reasons')
        coverage['excluded_step_reasons_sample']=dict(count=len(reasons),sample=dict(list(reasons.items())[:evidence_limit]),truncated=len(reasons)>evidence_limit)
    return result


def compact_summary(report, *, top=10):
    if type(top) is not int or not 1<=top<=100:raise ValueError('top must be between 1 and 100')
    if report.get('schema_version')!=1 or not isinstance(report.get('metadata'),dict):
        raise ValueError('Expected a profiling-analyze report_data object')
    views=[]
    for view in report.get('views',[]):
        if view['selection']!='overview':continue
        hotspots=view.get('hotspots',view.get('operators',[]))
        rows=[]
        for op in hotspots[:top]:
            row={key:deepcopy(op[key]) for key in ('name','variant_id','input_shapes','input_dtypes','input_formats',
                 'output_shapes','output_dtypes','output_formats','missing_signature_fields','count','duration_ns',
                 'kernel_share_pct','cumulative_share_pct') if key in op}
            row['evidence']=_sample(op.get('source_event_ids',[]),8)
            rows.append(row)
        views.append(dict(scope=view['scope'],status=view['status'],
            step_selection=_sample(view.get('step_ids',[]),8),
            metrics={key:_metric(value) for key,value in view.get('metrics',{}).items()},
            hotspot_grouping='name_shape_dtype_format' if 'hotspots' in view else 'legacy_name_only',
            hotspot_count=len(hotspots),hotspots=rows,hotspots_truncated=len(hotspots)>top))
    meta=report['metadata']
    result=dict(schema_version='profiling-analyze-summary/1',report_schema_version=report['schema_version'],
        metadata={key:deepcopy(meta[key]) for key in ('rank_id','trace_digest','config_hash','first_step_id','batch_size') if key in meta},
        parameters=deepcopy(report.get('parameters',{})),overview=views,
        references=dict(report='report_data.json',html='workload_report.html'),
        limitations=['Projection of saved report values; does not revalidate original inputs',
                    'Device observations are not request latency or proof of a bottleneck',
                    'Evidence IDs and hotspot rows are bounded samples; complete records remain in the report'])
    if 'rank_overview' in report:
        from .rank_operators import operator_statistics
        overview=report['rank_overview']
        result['reference_rank_only_views']=True
        result['multi_rank']=dict(rank_ids=overview.get('rank_ids',[]),reference_rank=overview.get('reference_rank'),
            operator_grouping=report.get('rank_operators',{}).get('grouping','legacy_name_only'),
            aligned_step_count=len(overview.get('aligned_steps',[])),
            included_step_count=sum(not g.get('excluded_from_overview') for g in overview.get('aligned_steps',[])),
            selection={key:deepcopy(value) for key,value in overview.get('selection',{}).items()
                       if isinstance(value,(str,int,float,bool,type(None)))},operator_hotspots={})
        if 'rank_operators' in report:
            for scope in ('model','main','draft'):
                block=report['rank_operators'].get('statistics',{}).get(scope)
                if block is None and 'samples' in report['rank_operators']:
                    block=operator_statistics(report['rank_operators'],overview,scope)
                if block is None:
                    result['multi_rank']['operator_hotspots'][scope]=dict(status='unavailable',reason='saved_overview_statistics_missing')
                    continue
                result['multi_rank']['operator_hotspots'][scope]=dict(step_count=block['step_count'],rank_ids=block['rank_ids'],
                    excluded_ranks=block['excluded_ranks'],hotspot_count=len(block['operators']),
                    hotspots=[{key:value for key,value in row.items() if key!='rank_values'} for row in block['operators'][:top]],
                    hotspots_truncated=len(block['operators'])>top)
    bundles = report.get('supplementary_reports') or ([report['supplementary']] if report.get('supplementary') else [])
    if bundles:
        result['supplementary'] = [dict(rank_id=b['rank_id'], entry_input_count=len(b['entry_inputs']),
            entry_inputs_sample=_sample(b['entry_inputs'], min(top, 10)), entry_contract_status=b['entry_contract']['status'],
            source_statuses={key: dict(status=s['status'], row_count=s['row_count'], scope=s['scope'],
                                      source=s.get('source')) for key, s in b['sources'].items()},
            exporter_free=b['sources']['exporter_free']['rows'],
            device_metadata=b.get('device_metadata', {}),
            kv_tensors=dict(status=b.get('kv_tensors', {}).get('status'),
                            row_count=len(b.get('kv_tensors', {}).get('rows', [])),
                            sample=b.get('kv_tensors', {}).get('rows', [])[:top],
                            sources=b.get('kv_tensors', {}).get('sources', [])),
            device_coverage={k: v for k, v in b.get('device_coverage', {}).items() if k != 'samples'},
            phase_samples=[{k: v for k, v in s.items() if k not in ('intervals', 'source_event_ids')} for s in b.get('phase_samples', [])],
            capture_sources=compact_capture_sources(b.get('capture_sources', {})),
            missing_data=b.get('missing_data', []),
            dispatch_reconciliation=b['dispatch_reconciliation']) for b in bundles]
    return result


def write_summary(report, path, *, top=10):
    value=compact_summary(report,top=top)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    return value
