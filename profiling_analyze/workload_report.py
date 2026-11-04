"""Produce the agreed offline Decode workload report from the canonical model."""
import csv
import hashlib
import json
from pathlib import Path

from .attribution import export_associations
from .resource_estimates import ResourceEstimator, load_hardware


def _write_json(path, value):
    with path.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False,
                  indent=None if path.name.removesuffix('.new') == 'report_data.json' else 2,
                  separators=(',', ':') if path.name.removesuffix('.new') == 'report_data.json' else None)


def _csv(path, records, fallback):
    fields = list(dict.fromkeys(k for row in records for k in row)) or list(fallback)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})


def _file_evidence(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return dict(path=str(path.resolve()),size_bytes=path.stat().st_size,sha256=h.hexdigest())


def _run_parameters(model, hardware, batch_size=None):
    runtime=model.get('runtime_evidence',{})
    parameters=runtime.get('parameters',{})
    text=['# 本次运行参数与报告假设','',
          '参数来自用户确认的源码和启动脚本。缺少负载客户端记录的字段标为未提供。',
          '', '| 参数 | 值 | 来源 |','| --- | --- | --- |']
    def escape(value):
        if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False)
        return str(value).replace('|','\\|').replace('\n',' ')
    for k,v in parameters.items():text.append(f'| {escape(k)} | {escape(v)} | runtime_evidence.parameters |')
    if not parameters:text.append('| 运行脚本参数 | 未提供 | 无 runtime_evidence |')
    if batch_size is not None:
        text.append(f'| batch size（每 rank，分析假设） | {batch_size} | 用户确认；复现参数 --batch-size {batch_size}；非逐轮实测 |')
    speculative = parameters.get('--speculative-config', {})
    candidates = speculative.get('num_speculative_tokens') if isinstance(speculative, dict) else None
    if type(candidates) is int and candidates >= 0:
        text.append(f'| draft 投机步数（含 bonus token） | {candidates + 1} = {candidates} + 1 | num_speculative_tokens + 1；非实际接受数或 forward 次数 |')
    text.extend(['', '## 硬件规格（默认估算假设）' if hardware['source'].startswith('default') else '## 调用者提供的估算规格',
                 '', f"- 芯片规格：{hardware['name']}",f"- 来源：{hardware['source']}",
                 '- 精度峰值（TFLOPS）：'+json.dumps(hardware['peak_tflops'],ensure_ascii=False),
                 f"- HBM 带宽：{hardware['hbm_bandwidth_bytes_s']} bytes/s；容量：{hardware['hbm_capacity_bytes']} bytes",
                 f"- I/O 带宽：{hardware['io_bandwidth_bytes_s']} bytes/s（配置带宽；链路利用率还需实测流量）",
                 '', '## 统计范围与缺失项', '', '- 默认概览排除首个执行 step，首轮数据单列；是否属于 warmup 需运行证据。',
                 '- 单 rank 概览纳入后续 step；多 rank 汇总另按共同有效 step 筛选，保留符合范围的慢轮。',
                 '- 比例按累计分子除以累计分母计算。',
                 '- 候选 token 数取自配置；输出 token 数、TPOT、tokens/s 和接受率需运行记录，缺失时标为未测量。',
                 '- MFU、实测 HBM/网络利用率需要工作量、计数器语义或流量证据。效率系数、倍率和固定开销只在有测量依据时采用。'])
    return '\n'.join(text)+'\n'


def validate_report(data):
    """Independent schema/invariant checks shared by CLI and reproduction."""
    if data.get('schema_version') != 1:raise ValueError('Unsupported report schema')
    steps=data['steps'];ids={s['step_id'] for s in steps}
    if len(ids)!=len(steps):raise ValueError('Repeated report step identity')
    first=data['metadata']['first_step_id']
    if first is not None and first not in ids:raise ValueError('Invalid first step')
    overview=set(data['metadata']['overview_step_ids'])
    if overview != ids-({first} if first else set()):raise ValueError('Overview must exclude only first step')
    pairs=set()
    for view in data['views']:
        pair=(view['selection'],view['scope'])
        if pair in pairs:raise ValueError('Repeated report view')
        pairs.add(pair)
        expect=overview if view['selection']=='overview' else {view['selection']}
        if set(view['step_ids'])!=expect or not expect <= ids:raise ValueError('Inconsistent view step filter')
        ops=view['operators']
        if 'hotspots' in view:
            hotspots=view['hotspots']
            if len({row['variant_id'] for row in hotspots})!=len(hotspots):
                raise ValueError('Repeated hotspot variant identity')
            for field in ('duration_ns','count'):
                if sum(row[field] for row in hotspots)!=sum(row[field] for row in ops):
                    raise ValueError('Hotspot variants do not conserve operator '+field)
        if ops and sum(float(x['duration_ns']) for x in ops)>0:
            if abs(sum(float(x['kernel_share_pct']) for x in ops)-100)>0.002:
                raise ValueError('Operator shares do not sum to their denominator')
        for metric in view['metrics'].values():
            if not isinstance(metric,dict) or 'value' not in metric or 'unit' not in metric:
                raise ValueError('Report metric missing explicit value/unit')
    expected={(selection,scope) for selection in ['overview',*ids] for scope in ('model','main','draft')}
    if pairs!=expected:raise ValueError('Missing report selection/scope view')
    json.dumps(data,allow_nan=False)
    return dict(passed=True,step_count=len(steps),overview_step_count=len(overview),first_step_id=first,
                view_count=len(pairs),operator_share_denominators_verified=True,
                first_excluded_consistently=True,scope='single rank; canonical membership unchanged')


def refresh_gaps(directory):
    """Refresh only gap-derived outputs from the report's saved canonical audit rows."""
    from .workload_data import refresh_gap_metrics
    from .workload_html import render_report
    directory = Path(directory)
    data = json.loads((directory / 'report_data.json').read_text(encoding='utf-8'))
    validate_report(data)
    refresh_gap_metrics(data)
    validation = validate_report(data)
    pending = []
    try:
        for name in ('report_data.json', 'report_validation.json', 'report_views.csv', 'workload_report.html'):
            target = directory / name
            staged = directory / ('workload_report.new.html' if name == 'workload_report.html' else name + '.new')
            if staged.exists():
                raise ValueError(f'Refresh staging file already exists: {staged}')
            pending.append((staged, target))
        _write_json(pending[0][0], data)
        _write_json(pending[1][0], validation)
        _csv(pending[2][0], [dict(selection=v['selection'], scope=v['scope'], step_ids=v['step_ids'], status=v['status'],
             **{k: m['value'] for k, m in v['metrics'].items()}) for v in data['views']], ['selection', 'scope'])
        render_report(data, pending[3][0])
        for staged, target in pending:
            staged.replace(target)
    finally:
        for staged, _ in pending:
            if staged.exists():
                staged.unlink()
    from .summary import write_summary
    write_summary(data,directory/'summary.json')
    return validation


def refresh_ratios(directory):
    """Refresh heatmap aggregates and their exports using the saved CSV audit."""
    from .workload_data import refresh_resource_ratios
    from .workload_html import render_report
    directory = Path(directory)
    data = json.loads((directory / 'report_data.json').read_text(encoding='utf-8'))
    validate_report(data)
    refresh_resource_ratios(data)
    validation = validate_report(data)
    operators, signatures = [], []
    for view in data['views']:
        for op in view['operators']:
            operators.append(dict(selection=view['selection'], scope=view['scope'],
                                  **{k: v for k, v in op.items() if k != 'signatures'}))
            signatures.extend(dict(selection=view['selection'], scope=view['scope'], name=op['name'], **sig)
                              for sig in op['signatures'])
    names = ('report_data.json', 'report_operators.csv', 'report_signatures.csv', 'workload_report.html')
    pending = [(directory / ('workload_report.ratio-new.html' if name.endswith('.html') else name + '.new'),
                directory / name) for name in names]
    if any(staged.exists() for staged, _ in pending):
        raise ValueError('Ratio refresh staging files already exist')
    try:
        _write_json(pending[0][0], data)
        _csv(pending[1][0], operators, ['selection', 'scope', 'name'])
        _csv(pending[2][0], signatures, ['selection', 'scope', 'name', 'signature_id'])
        render_report(data, pending[3][0])
        for staged, target in pending:
            staged.replace(target)
    finally:
        for staged, _ in pending:
            if staged.is_file():
                staged.unlink()
    from .summary import write_summary
    write_summary(data,directory/'summary.json')
    return validation


def analyze(profile, directory, events, model, *, hardware=None, communication_config=None, batch_size=None, test_conditions=None,
            _context=None, export_timeline=True, export_association_details=True, export_detail_csv=True):
    from .workload_data import build_report
    from .workload_html import render_report
    from .timeline import analyze as render_timeline
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError('batch_size must be a positive integer')
    if any(type(v) is not bool for v in (export_timeline, export_association_details, export_detail_csv)):
        raise ValueError('Report export options must be booleans')
    directory=Path(directory); profile=Path(profile)
    if directory.resolve()==profile.resolve() or directory.resolve() in profile.resolve().parents or profile.resolve() in directory.resolve().parents:
        raise ValueError('Report output must be separate from profiling input')
    if directory.exists() and any(directory.iterdir()):raise ValueError('Report output must be absent or empty')
    hardware=hardware if hardware is not None else load_hardware()
    from .analysis_context import prepare
    _context = prepare(events, model, communication_config, _context)
    estimator=(_context.estimator if _context is not None and _context.estimator is not None
               else ResourceEstimator(model,hardware))
    data=build_report(events,model,profile/'kernel_details.csv',hardware=hardware,
                      estimator=estimator,communication_config=communication_config, _context=_context)
    if batch_size is not None:
        data['metadata']['batch_size'] = dict(value=batch_size, status='assumed',
                                            source='用户确认的分析假设', scope='per_rank')
    data['resource_rule_evidence']=estimator.source_evidence
    runtime=model.get('runtime_evidence',{})
    data['parameters']=runtime.get('parameters',{})
    data['model_config']=runtime.get('model_fields',{})
    data['runtime_derived_config']=runtime.get('derived_config',{})
    from .test_conditions import attach_test_conditions
    attach_test_conditions(data, test_conditions)
    data['supplementary'] = _context.supplementary(profile)
    data['sources']={name:_file_evidence(profile/name) for name in ('trace_view.json','kernel_details.csv')}
    info_files=list(profile.parent.glob('profiler_info_*.json'))
    if len(info_files)==1:
        info=info_files[0]
        raw=json.loads(info.read_text(encoding='utf-8-sig'))
        data['capture']={k:raw.get(k) for k in ('config','torch_npu_version','cann_version','rank_id')}
        data['sources']['profiler_info']=_file_evidence(info)
    data['assets']=dict(timeline_html='timeline/timeline.html',trace_json='timeline/timeline_trace.json',
                        kernels_csv='report_kernels.csv',views_csv='report_views.csv',operators_csv='report_operators.csv',
                        signatures_csv='report_signatures.csv',evidence_json='associations/runtime_evidence.json' if runtime else 'associations/step_attribution.json',
                        parameters='run_parameters.md',data_json='report_data.json',
                        hotspots_csv='report_hotspots.csv',summary_json='summary.json')
    data['assets']['test_conditions_json'] = 'test_conditions.json'
    data['assets'].update(supplementary_json='supplementary_data.json', entry_inputs_csv='entry_inputs.csv',
                         host_operators_csv='host_operator_summary.csv', host_apis_csv='host_api_summary.csv',
                         exporter_free_csv='exporter_free.csv')
    data['metadata']['exports'] = dict(timeline=export_timeline, associations=export_association_details,
                                      detail_csv=export_detail_csv)
    if not export_timeline:
        for key in ('timeline_html', 'trace_json'):
            data['assets'].pop(key)
    if not export_association_details:
        data['assets'].pop('evidence_json')
    if not export_detail_csv:
        for key in ('kernels_csv', 'views_csv', 'operators_csv', 'signatures_csv', 'hotspots_csv'):
            data['assets'].pop(key)
    validation=validate_report(data)
    directory.mkdir(parents=True,exist_ok=True)
    from .supplementary import export as export_supplementary, verify_sources
    export_supplementary(data['supplementary'], directory)
    _write_json(directory/'report_data.json',data)
    _write_json(directory/'test_conditions.json',data['test_conditions'])
    from .summary import write_summary
    write_summary(data,directory/'summary.json')
    if export_detail_csv:
        _csv(directory/'report_hotspots.csv',[dict(selection=v['selection'],scope=v['scope'],**row)
              for v in data['views'] for row in v['hotspots']],['selection','scope','name','variant_id'])
    _write_json(directory/'report_validation.json',validation)
    if export_detail_csv:
        _csv(directory/'report_kernels.csv',data['kernels'],['source_event_id','status'])
        _csv(directory/'report_views.csv',[dict(selection=v['selection'],scope=v['scope'],step_ids=v['step_ids'],status=v['status'],
              **{k:m['value'] for k,m in v['metrics'].items()}) for v in data['views']],['selection','scope'])
    operators=[];signatures=[]
    for view in data['views'] if export_detail_csv else ():
        for op in view['operators']:
            operators.append(dict(selection=view['selection'],scope=view['scope'],**{k:v for k,v in op.items() if k!='signatures'}))
            for sig in op['signatures']:
                signatures.append(dict(selection=view['selection'],scope=view['scope'],name=op['name'],**sig))
    if export_detail_csv:
        _csv(directory/'report_operators.csv',operators,['selection','scope','name'])
        _csv(directory/'report_signatures.csv',signatures,['selection','scope','name','signature_id'])
    if export_association_details:
        export_associations(model,directory/'associations')
    if export_timeline:
        render_timeline(events,model,directory/'timeline')
    (directory/'run_parameters.md').write_text(_run_parameters(model,hardware,batch_size),encoding='utf-8')
    render_report(data,directory/'workload_report.html')
    verify_sources(data['supplementary'])
    return data
