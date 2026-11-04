"""Rank-local timing snapshots using the canonical workload calculations."""
from .workload_data import _communication, _EvidenceCatalog, _jsonable, _metric


def build_timing_report(events, model, communication_config=None, *, _context=None, include_drilldown=True):
    from .analysis_context import prepare
    context = prepare(events, model, communication_config, _context)
    config, ordered, rows = context.config, context.ordered, context.rows
    step_rows = context.timing_rows()
    catalog = _EvidenceCatalog()
    by_step = context.by_step
    views = []
    for sid in ordered:
        step = step_rows[sid]
        for scope in ('model', 'main', 'draft'):
            span = step['scopes'][scope]
            selected = [r for r in by_step[sid] if r['scope'] in (('main', 'draft') if scope == 'model' else (scope,))]
            comm = _communication(selected, [sid], scope, config, catalog)
            values = dict(duration_ns=span['span_ns'], busy_ns=span['busy_ns'],
                          host_duration_ns=step['host_duration_ns'] if span['span_ns'] is not None else None,
                          communication_union_ns=comm['metrics']['communication_union_ns']['value'],
                          main_to_draft_gap_ns=step['main_to_draft_gap_ns'],
                          main_internal_gap_ns=step['scopes']['main']['gap_ns'],
                          draft_internal_gap_ns=step['scopes']['draft']['gap_ns'])
            views.append(dict(selection=sid, scope=scope, step_ids=[sid], status=span['status'],
                              metrics={k: _metric(v, 'ns', '单 rank 单 step；与 workload_data 共用边界、并集和通信计算') for k, v in values.items()},
                              operators=[], conclusions=[]))
    for scope in ('model', 'main', 'draft'):
        singles = [v for v in views if v['scope'] == scope and v['selection'] in ordered[1:]]
        metrics = {}
        for key in ('duration_ns', 'busy_ns', 'host_duration_ns', 'communication_union_ns',
                    'main_to_draft_gap_ns', 'main_internal_gap_ns', 'draft_internal_gap_ns'):
            values = [v['metrics'][key]['value'] for v in singles if v['metrics'][key]['value'] is not None]
            value = (sum(values) if key == 'communication_union_ns' else sum(values)/len(values)) if values else None
            metrics[key] = _metric(value, 'ns', '单 rank 概览；跨 rank 统计使用逐 step 值')
        views.append(dict(selection='overview', scope=scope, step_ids=ordered[1:], status='partial', metrics=metrics,
                          operators=[], conclusions=[]))
    drilldown = context.drilldown([], {}, catalog) if include_drilldown else None
    return _jsonable(dict(schema_version=1, drilldown=drilldown, metadata=dict(rank_id=model['rank_id'], trace_digest=model['trace_digest'],
                         config_hash=config.config_hash, first_step_id=ordered[0] if ordered else None,
                         overview_step_ids=ordered[1:], step_count=len(ordered), report_kind='multi_rank_timing',
                         phase='observed_model_execution', association_rules_version=2),
                         steps=list(step_rows.values()), views=views,
                         parameters=model.get('runtime_evidence', {}).get('parameters', {}),
                         policies=dict(completeness='已关联成员的观测时长；不声明端到端完整采集')))
