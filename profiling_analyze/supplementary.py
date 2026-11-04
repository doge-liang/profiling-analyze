"""Same-capture CSV evidence and conservative observed model-entry tensors."""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

FILES = ('operator_details.csv', 'api_statistic.csv', 'step_trace_time.csv')
SIGNATURES = ('Input Shapes', 'Input Data Types', 'Input Formats',
              'Output Shapes', 'Output Data Types', 'Output Formats')
ENTRY_CONTRACT = Path(__file__).resolve().parents[1] / 'configs/network-input-reviewed.json'
FREE_FIELDS = ('Computing', 'Communication(Not Overlapped)', 'Overlapped', 'Communication',
               'Free', 'Stage', 'Bubble', 'Communication(Not Overlapped and Exclude Receive)', 'Preparing')


def file_info(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    readable = Path('\\\\?\\' + str(path)) if os.name == 'nt' and not str(path).startswith('\\\\') else path
    with readable.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return dict(path=str(path), size_bytes=path.stat().st_size, sha256=h.hexdigest())


def _number(raw, integer=False):
    if raw is None or str(raw).strip() in ('', 'N/A', 'NA', 'None', 'null'):
        return None
    try:
        value = Decimal(str(raw).strip())
        if not value.is_finite() or value < 0 or (integer and value != value.to_integral_value()):
            raise ValueError('nonnegative finite number required')
        result = int(value) if integer else float(value)
        if not math.isfinite(result):
            raise ValueError('number out of range')
        return result
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError('invalid numeric field') from exc


def api_category(name, level=''):
    if name in ('aclmdlRIExecuteAsync', 'aclmdlExecuteAsync'):
        return 'graph_dispatch'
    if name in ('aclrtLaunchKernel', 'aclrtLaunchKernelWithHostArgs', 'aclrtLaunchKernelV2'):
        return 'kernel_dispatch'
    if name.startswith(('aclrtMemcpy', 'aclrtMemset')):
        return 'copy'
    if name.startswith('aclrtSynchronize'):
        return 'synchronization'
    if name.startswith(('aclrtRecordEvent', 'aclrtResetEvent', 'aclrtStreamWaitEvent')):
        return 'event_management'
    if name.startswith('aclnn'):
        return 'operator_api'
    return 'other'


def _read_csv(profile, name, consumer, required, expected_device=None):
    path = Path(profile) / name
    result = dict(file=name, path=str(path.resolve()), status='not_collected', columns=[], row_count=0,
                  invalid_row_count=0, issues=[], rows=[], scope='capture_export', canonical_steps=None)
    if not path.is_file():
        return result
    result['source'] = file_info(path)
    result['status'] = 'available'
    try:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, strict=True)
            result['columns'] = reader.fieldnames or []
            if len(set(result['columns'])) != len(result['columns']):
                raise ValueError('duplicate CSV column')
            missing = [label for label, aliases in required.items() if not set(aliases) & set(result['columns'])]
            if missing:
                result.update(status='unsupported_schema', missing_columns=missing)
            else:
                for line, raw in enumerate(reader, 2):
                    result['row_count'] += 1
                    device = raw.get('Device_id')
                    if expected_device is not None and device not in (None, '', 'host', str(expected_device)):
                        raise ValueError('device_id_conflict')
                    try:
                        if None in raw:
                            raise ValueError('row has surplus columns')
                        consumer(raw, line, result)
                    except (ValueError, TypeError) as exc:
                        result['invalid_row_count'] += 1
                        if len(result['issues']) < 20:
                            result['issues'].append(dict(csv_line=line, reason=str(exc)))
        if result['status'] == 'available':
            result['status'] = 'partial' if result['invalid_row_count'] else 'available' if result['row_count'] else 'empty'
    except (UnicodeError, csv.Error, ValueError) as exc:
        result.update(status='invalid', rows=[], issues=[dict(reason=str(exc))])
    if file_info(path) != result['source']:
        raise ValueError('Supplementary input changed while reading: ' + name)
    return result


def read_sources(profile):
    profile = Path(profile)
    from .device_identity import resolve_device
    identity = resolve_device(profile)
    device = identity['device_id'] if identity['status'] == 'verified' else None
    host_groups = {}
    def host(raw, line, result):
        name = (raw.get('Name') or '').strip()
        if not name:
            raise ValueError('missing operator name')
        own, total = _number(raw.get('Host Self Duration(us)')), _number(raw.get('Host Total Duration(us)'))
        key = name, raw.get('Input Shapes') or None
        item = host_groups.setdefault(key, dict(name=name, input_shapes=key[1], count=0,
            host_self_us=0, host_total_us=0, self_valid_count=0, total_valid_count=0, csv_lines_sample=[]))
        item['count'] += 1
        for value, field, count in ((own, 'host_self_us', 'self_valid_count'), (total, 'host_total_us', 'total_valid_count')):
            if value is not None:
                item[field] += value
                item[count] += 1
        if len(item['csv_lines_sample']) < 8:
            item['csv_lines_sample'].append(line)
    operators = _read_csv(profile, FILES[0], host,
        {k: [k] for k in ('Name', 'Host Self Duration(us)', 'Host Total Duration(us)')}, device)
    if operators['status'] not in ('invalid', 'unsupported_schema', 'not_collected'):
        for item in host_groups.values():
            for field, count in (('host_self_us', 'self_valid_count'), ('host_total_us', 'total_valid_count')):
                if item[count] != item['count']:
                    item[field] = None
                    if operators['status'] == 'available':
                        operators['status'] = 'partial'
        operators['rows'] = sorted(host_groups.values(), key=lambda r: (-(r['host_self_us'] or 0), r['name'], r['input_shapes'] or ''))
    operators['semantics'] = 'Host Self/Total operator sums in the original export; Total includes children; neither is step wall time or CPU utilization.'

    aliases = {'total_us': ('Time(us)', 'Total Time(us)'), 'count': ('Count',),
               'avg_us': ('Avg(us)', 'Avg Time(us)'), 'min_us': ('Min(us)', 'Min Time(us)'),
               'max_us': ('Max(us)', 'Max Time(us)'), 'variance': ('Variance',)}
    def api(raw, line, result):
        name = (raw.get('API Name') or '').strip()
        if not name:
            raise ValueError('missing API name')
        row = dict(name=name, level=raw.get('Level'), device_id=raw.get('Device_id'), csv_line=line,
                   category=api_category(name, raw.get('Level')))
        for key, fields in aliases.items():
            row[key] = _number(next((raw[f] for f in fields if f in raw), None), integer=key == 'count')
        row['mean_check'] = 'unavailable'
        if row['count'] and row['avg_us'] is not None and row['total_us'] is not None:
            row['mean_check'] = 'consistent' if abs(row['avg_us'] - row['total_us'] / row['count']) <= 0.002 else 'differs'
        result['rows'].append(row)
    apis = _read_csv(profile, FILES[1], api, {'API Name': ['API Name'], 'Count': ['Count'], 'Time': aliases['total_us']}, device)
    apis['semantics'] = 'Time is already cumulative; API levels/categories may overlap. No sum across levels or allocation to canonical steps.'

    def free(raw, line, result):
        reported_step = raw.get('Step')
        row = dict(csv_line=line, device_id=raw.get('Device_id'), exporter_step=reported_step,
                   scope='capture_export' if not reported_step or not reported_step.strip() else 'exporter_step_unmapped',
                   canonical_step_id=None, metrics_us={key: _number(raw.get(key)) for key in FREE_FIELDS})
        result['rows'].append(row)
    free_times = _read_csv(profile, FILES[2], free, {'Free': ['Free']}, device)
    free_times['semantics'] = 'Exporter-defined Free; window and task classification are not canonical-step or hardware-idle certification. Never divide by step count.'
    for item in (operators, apis, free_times):
        item['device_identity'] = identity
        if identity['status'] == 'conflict' and 'Device_id' in item.get('columns', []):
            item.update(status='invalid', rows=[], issues=[dict(reason='device_identity_conflict')])
    return dict(host_operators=operators, apis=apis, exporter_free=free_times)


def verify_sources(bundle):
    if bundle.get('capture_sources'):
        from .capture_sources import verify
        verify(bundle['capture_sources'])
    extra = [*bundle.get('device_metadata', {}).get('sources', []),
             *bundle.get('device_coverage', {}).get('identity', {}).get('sources', []),
             *bundle.get('kv_tensors', {}).get('sources', []),
             *bundle.get('phase_audit', {}).get('sources', [])]
    if bundle.get('device_coverage', {}).get('source'):
        extra.append(bundle['device_coverage']['source'])
    if bundle.get('device_coverage', {}).get('identity_source'):
        extra.append(bundle['device_coverage']['identity_source'])
    for source in extra:
        if file_info(source['path']) != source:
            raise ValueError('Additional evidence changed: ' + source['path'])
    for item in bundle['sources'].values():
        for source in item.get('device_identity', {}).get('sources', []):
            if file_info(source['path']) != source:
                raise ValueError('Device identity evidence changed: ' + source['path'])
        if item.get('source'):
            if file_info(item['path']) != item['source']:
                raise ValueError('Supplementary input changed: ' + item['file'])
        elif Path(item['path']).exists():
            raise ValueError('Supplementary input appeared during analysis: ' + item['file'])
    entry = bundle.get('entry_contract', {})
    for item in [*entry.get('sources', []), *([entry['contract']] if entry.get('contract') else [])]:
        if file_info(item['path'])['sha256'] != item['sha256']:
            raise ValueError('Model entry source changed during analysis: ' + item['path'])


def entry_source_evidence(model):
    runtime = model.get('runtime_evidence', {})
    evidence = dict(status='unavailable', reason='reviewed_model_entry_contract_required', sources=[])
    contract = json.loads(ENTRY_CONTRACT.read_text(encoding='utf-8'))
    evidence['contract'] = file_info(ENTRY_CONTRACT)
    if runtime.get('model_fields', {}).get('model_type') != contract['model_type']:
        return evidence
    if runtime.get('parameters', {}).get('--tensor-parallel-size') not in ('1', 1):
        evidence['reason'] = 'entry_contract_requires_explicit_tp1'
        return evidence
    for key in contract['required_runtime_sources']:
        source = runtime.get('sources', {}).get(key, {})
        path = Path(source.get('path', ''))
        if source.get('status') != 'reviewed_source_match' or not path.is_file() or file_info(path)['sha256'] != source.get('sha256'):
            evidence['reason'] = 'entry_source_unverified:' + key
            return evidence
        evidence['sources'].append(dict(key=key, **file_info(path)))
    embedding = Path(runtime.get('runtime_root', '')) / contract['embedding']['path']
    if not embedding.is_file() or file_info(embedding)['sha256'] != contract['embedding']['sha256']:
        evidence['reason'] = 'embedding_source_unverified'
        return evidence
    evidence['sources'].append(dict(key='embedding', **file_info(embedding)))
    config = runtime.get('model_config', {})
    path = Path(config.get('path', ''))
    if not path.is_file() or file_info(path)['sha256'] != config.get('sha256'):
        evidence['reason'] = 'model_config_unverified'
        return evidence
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    evidence.update(status='verified', reason=contract['scope'], model_shape={key: cfg.get(key) for key in ('vocab_size', 'hidden_size')})
    evidence['sources'].append(dict(key='model_config', **file_info(path)))
    return evidence


def _parts(raw):
    return str(raw or '').strip().strip('"').split(';')


def _shape(raw):
    text = str(raw).strip().strip('[]()')
    if not text:
        return []
    dims = [int(n.strip()) for n in text.split(',')]
    if not dims or any(n <= 0 for n in dims):
        raise ValueError('nonpositive or dynamic shape')
    return dims


def extract_entry_inputs(model, kernels, evidence):
    """The reviewed TP=1 Cast -> Embedding prefix only; retain unhandled forwards."""
    from .workload_data import ROLES
    inputs, issues = [], []
    if evidence['status'] != 'verified':
        return inputs, [dict(reason=evidence['reason'])]
    device = {e['source_index']: e for e in model['events']}
    matched = defaultdict(list)
    for k in kernels:
        if k['status'] == 'matched':
            matched[k['source_event_id']].append(k)
    for f in model['forwards']:
        role = ROLES.get(f.get('role'))
        if not role:
            continue
        fid = f['device_forward_id']
        reason = None
        owners = f.get('cpu_step_ids', [])
        if not f.get('role_verified') or len(owners) != 1 or f.get('step_association_confidence') == 'conflict':
            issues.append(dict(forward_id=fid, reason='forward_role_or_owner_unverified'))
            continue
        members = sorted((device[i] for i in f['member_indices']), key=lambda e: (e['start_ns'], e['source_index']))
        # Skip only explicit control markers, never unknown compute/copy kernels.
        prefix = [e for e in members if not e['name'].startswith(('DAVID_EVENT_', 'EVENT_')) and e['name'] != 'MODEL_EXECUTE'][:2]
        if len(prefix) != 2 or [e['name'] for e in prefix] != ['aclnnInplaceCopy_CastAiCore_Cast', 'aclnnEmbedding_GatherV2AiCore_GatherV2']:
            issues.append(dict(forward_id=fid, reason='unsupported_or_incomplete_entry_prefix'))
            continue
        records = [matched[e['event_id']] for e in prefix]
        if any(len(r) != 1 for r in records):
            reason = 'entry_csv_match_not_unique'
        else:
            cast, embedding = (r[0] for r in records)
            if any(r.get('owner') != owners[0] or r.get('device_forward_ids') != [fid] for r in (cast, embedding)):
                reason = 'entry_membership_not_unique'
            elif prefix[0]['pid'] != prefix[1]['pid'] or prefix[0]['stream'] != prefix[1]['stream'] or prefix[0]['end_ns'] > prefix[1]['start_ns']:
                reason = 'entry_stream_or_order_conflict'
        if reason:
            issues.append(dict(forward_id=fid, reason=reason))
            continue
        try:
            c, e = cast['raw'], embedding['raw']
            c_in, c_out = _parts(c['Input Shapes']), _parts(c['Output Shapes'])
            shapes, dtypes, formats = [_parts(e[key]) for key in ('Input Shapes', 'Input Data Types', 'Input Formats')]
            token_shape = _shape(c_in[0])
            expected = evidence['model_shape']
            weight = _shape(shapes[0]); out = _shape(_parts(e['Output Shapes'])[0])
            valid = (len(c_in) == len(c_out) == 1 and len(shapes) == len(dtypes) == len(formats) == 3
                     and len(token_shape) in (1, 2) and _shape(c_out[0]) == _shape(shapes[1]) == token_shape
                     and _parts(c['Input Data Types']) == ['INT32'] and _parts(c['Output Data Types']) == ['INT64']
                     and dtypes[1] == 'INT64' and _parts(c['Input Formats']) == _parts(c['Output Formats']) == ['ND']
                     and formats[1] == 'ND' and weight == [expected['vocab_size'], expected['hidden_size']]
                     and out == token_shape + [expected['hidden_size']])
            if not valid:
                raise ValueError('entry_signature_not_supported')
        except (KeyError, ValueError, IndexError, TypeError):
            issues.append(dict(forward_id=fid, reason='entry_signature_not_supported'))
            continue
        inputs.append(dict(step_id=owners[0], forward_id=fid, role=role, parameter='input_ids',
            boundary='model_input_before_embedding_cast', shape=token_shape, dtype='INT32', format='ND',
            consumer_dtype='INT64', execution_token_positions=math.prod(token_shape), effective_tokens=None, padding_tokens=None,
            count_status='execution_shape_observed_effective_count_unavailable',
            identity_status='source_contract_and_entry_prefix_inferred_no_tensor_address',
            source_event_ids=[e['event_id'] for e in prefix], csv_lines=[cast['csv_line'], embedding['csv_line']],
            formula='product(input_ids.shape); includes any padding/speculative candidates',
            missing_inputs=['positions', 'valid_lengths_or_mask'], membership_quality=f.get('step_association_confidence')))
    return inputs, issues


def collect(profile, model, kernels, dispatch_samples, rank_id=None):
    sources = read_sources(profile)
    contract = entry_source_evidence(model)
    entry_inputs, entry_issues = extract_entry_inputs(model, kernels, contract)
    unique = {}
    for sample in dispatch_samples:
        if sample.get('side') != 'host' or sample.get('stage') != 'dispatch':
            continue
        for event in sample['intervals']:
            unique[event['source_event_id']] = event
    observed = defaultdict(list)
    for event in unique.values():
        observed[event['name'].removeprefix('AscendCL@')].append(event)
    comparisons = []
    for row in sources['apis']['rows']:
        if row['level'] not in (None, '', 'acl') or row['name'] not in observed:
            continue
        events = observed[row['name']]
        total = sum(e['end_ns'] - e['start_ns'] for e in events) / 1000
        same_count = len(events) == row['count']
        comparisons.append(dict(name=row['name'], csv_count=row['count'], linked_count=len(events),
            csv_total_us=row['total_us'], linked_total_us=total,
            status=('equal' if row['total_us'] is not None and abs(total - row['total_us']) <= 0.01 else 'differs') if same_count else 'linked_subset_or_scope_difference'))
    bundle = dict(schema_version=1, rank_id=rank_id or model['rank_id'], trace_digest=model['trace_digest'],
        sources=sources, entry_contract=contract, entry_inputs=entry_inputs, entry_issues=entry_issues,
        dispatch_reconciliation=comparisons, kernel_signatures=dict(row_count=len(kernels),
            matching_counts=dict(Counter(k['status'] for k in kernels)),
            nonempty_fields={field: sum(bool(k['raw'].get(field, '').strip()) for k in kernels) for field in SIGNATURES}),
        scope_policy='CSV export summaries retain their original range; entry_inputs and dispatch samples retain canonical membership. No summary is divided by step count.')
    verify_sources(bundle)
    return bundle


def missing_data_ledger(bundle):
    """Actionable metric statuses, separate from numeric values and capture scope."""
    samples = bundle.get('phase_samples', [])
    rows = []
    for side, stage, label in [('host', 'input_prepare', 'Host 输入准备'),
                                ('host', 'output_return', 'Host 输出返回'),
                                ('npu', 'sampling_verify', 'NPU Sampling/Verify'),
                                ('npu', 'input_prepare', 'NPU Input Prepare')]:
        selected = [s for s in samples if s['side'] == side and s['stage'] == stage and s['duration_ns'] is not None]
        rows.append(dict(metric=label, status='partial' if selected else 'association_unconfirmed',
            observed_step_count=len(selected), reason='已识别调用/设备成员子集' if selected else '源码契约、父子链或唯一设备关联未满足',
            next_action='查看逐 Step 阶段证据和未分类成员；不将局部调用推广为全部业务阶段'))
    coverage = bundle.get('device_coverage', {})
    rows.append(dict(metric='逐 Step Free', status='available' if coverage.get('coverage_verified') else 'coverage_unconfirmed',
        reason='全部导出任务与 trace 一一核验' if coverage.get('coverage_verified') else '任务类型、时钟或逐条匹配仍有缺口',
        next_action='按已导出任务口径查看窗口及补集；候选间隙不等于硬件整体空闲'))
    rows.extend([
        dict(metric='逐请求 / Step 的 Tokenizer / Detokenizer', status='scope_not_covered', reason='缺少请求与 Step 关联；前端进程原范围调用统计另列', next_action='补请求 ID 与轮次关联；已有前端命名调用不均摊到 Decode Step'),
        dict(metric='有效 token / Padding / 接受率 / 吞吐', status='runtime_values_missing', reason='入口执行 Shape 已有，有效长度与生成结果未记录', next_action='同次调度有效长度、mask、接受结果和请求完成时间；补 aisbench 结果'),
        dict(metric='positions / 完整入口参数', status='association_unconfirmed', reason='当前入口适配器只核验 input_ids', next_action='核验位置输入到位置编码算子的参数传递；逐 Forward 提取，不能仅按 Shape 相同配对'),
        dict(metric='KV Cache 实际精度', status='partial' if bundle.get('kv_tensors', {}).get('rows') else 'association_unconfirmed', reason='已核验 Attention 消费的 KV 存储张量；其他缓存组件仍需分别确认' if bundle.get('kv_tensors', {}).get('rows') else 'auto 配置不能证明全部缓存张量的实际 dtype', next_action='查看 ori_kv / cmp_kv 实测签名；不推广为全部缓存精度'),
        dict(metric='整卡 Cube / Vector 利用率', status='semantics_unconfirmed', reason='已有算子原始计数器及比例，整卡聚合语义未确认', next_action='查看算子指标；核验采样与核数聚合，不能将原始计数器累计直接除以墙钟'),
        dict(metric='实测 HBM 带宽 / 独立访存时间', status='counter_missing', reason='MTE 时间和逻辑张量字节不等于 HBM 总线流量；通算/访存可重叠', next_action='补同次 HBM 流量计数器及窗口；独立访存时间需对应事件或计数器定义'),
        dict(metric='通信字节 / 网络带宽', status='runtime_values_missing', reason='融合通信任务的张量容量不等于实际跨卡传输量', next_action='补实际传输字节、有效路由 token 数及通信范围；不按缓冲区容量估算实测值'),
        dict(metric='完整 MFU', status='coverage_unconfirmed', reason='仅有支持算子的工作量子集，实际精度峰值不齐', next_action='扩展有源码依据的算子公式，补对应精度峰值；保留现有子集估算'),
    ])
    if bundle.get('capture_sources'):
        from .capture_sources import ledger
        rows.extend(ledger(bundle['capture_sources']))
    return rows


def export(bundle, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if bundle.get('capture_sources'):
        from .capture_sources import export as export_capture
        export_capture(bundle['capture_sources'], directory)
    (directory / 'supplementary_data.json').write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    for name, rows in [('entry_inputs.csv', bundle['entry_inputs']),
                       ('kv_tensors.csv', bundle.get('kv_tensors', {}).get('rows', [])),
                       ('phase_samples.csv', bundle.get('phase_samples', [])),
                       ('device_gaps.csv', bundle.get('device_coverage', {}).get('samples', [])),
                       ('missing_data.csv', bundle.get('missing_data', [])),
                       ('host_operator_summary.csv', bundle['sources']['host_operators']['rows']),
                       ('host_api_summary.csv', bundle['sources']['apis']['rows']),
                       ('exporter_free.csv', bundle['sources']['exporter_free']['rows'])]:
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ['status']
        with (directory / name).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()} for row in rows)
