"""Read additional capture evidence without inventing request/step attribution."""
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile

from .json_stream import trace_records
from .supplementary import file_info

SCHEMA = 'profiling-analyze-capture-sources/1'
POLICY = ('原导出/前端进程范围；不按共同 Step 裁剪或均摊。同一共享来源只计一次。'
          '命名调用不证明请求身份；计数器和 waitNs 原值不等于墙钟或可消除等待。')
HOST_CALL = re.compile(r'(?:^|/)vllm/v1/engine/(detokenizer|output_processor|async_llm|core_client|input_processor)\.py\((\d+)\): ([\w.]+)$')
METADATA_TABLES = ('META_DATA', 'NPU_INFO', 'RANK_DEVICE_MAP', 'HOST_INFO', 'SESSION_TIME_INFO')
CLUSTER_TABLES = ('RankDeviceMap', 'ExpertHotspotInfo', 'ExpertDeploymentInfo', 'ClusterStepTraceTime')


def access_path(path):
    path = Path(path).resolve()
    return Path('\\\\?\\' + str(path)) if os.name == 'nt' and not str(path).startswith('\\\\') else path


def discover(profile):
    """Only known sibling locations; never search an unrelated ancestor tree."""
    profile = Path(profile).resolve()
    rank = profile.parent if profile.name == 'ASCEND_PROFILER_OUTPUT' else profile
    case = rank.parent if profile.name == 'ASCEND_PROFILER_OUTPUT' else profile
    candidates = []
    def add(kind, paths, scope):
        for path in sorted(set(paths)):
            if path.is_file():
                candidate = dict(kind=kind, path=str(path.resolve()), size_bytes=path.stat().st_size,
                                 scope=scope, association='directory_candidate_not_request_or_step_link')
                if kind.endswith('_database'):
                    candidate['sidecars'] = [dict(path=str(p.resolve()), size_bytes=p.stat().st_size)
                        for p in (Path(str(path)+'-wal'), Path(str(path)+'-journal')) if p.is_file()]
                candidates.append(candidate)
    add('profiler_database', profile.glob('ascend_pytorch_profiler_*.db'), 'rank_export')
    add('analysis_database', profile.glob('analysis.db'), 'rank_export')
    add('cluster_database', (case/'cluster_analysis_output').glob('cluster_analysis.db'), 'shared_capture')
    add('frontend_trace', [*case.glob('*.async_llm.*.pt.trace.json.gz'), *case.glob('*.async_llm.*.pt.trace.json')], 'frontend_process')
    add('mc2_raw', [p for p in rank.glob('PROF*/host/data/*mc2_comm_info.slice_*')
                    if re.search(r'\.slice_\d+$', p.name)], 'raw_capture')
    add('parser_log', [*rank.glob('logs/*CommunicationParser.log'), *rank.glob('logs/*MemoryViewParser.log')], 'parser_diagnostic')
    return candidates


def _union(intervals):
    end = None
    total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end if end is not None else a))
        end = max(end if end is not None else b, b)
    return total


def _ns(value):
    if value is None or isinstance(value, bool):
        raise ValueError('missing/non-numeric trace timestamp')
    number = Decimal(str(value)) * 1000
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError('invalid trace time or sub-nanosecond precision')
    return int(number)


def read_frontend(path):
    """Stream the whole trace; retain named engine calls, not arbitrary arguments."""
    source = file_info(path)
    result = dict(source=source, scope='frontend_process', status='available', event_count=0,
                  invalid_call_count=0, calls=[], rows=[], argument_keys=[],
                  trace_metadata={}, timestamp_basis='raw_trace_ts_us_base_preserved_separately_no_cross_clock_calibration',
                  canonical_step_id=None, request_id=None, output_tokens=None,
                  association='unconfirmed', reason='仅有命名函数调用；未建立请求或 Rank/Step 关联')
    keys, groups = Counter(), defaultdict(list)
    opener = gzip.open if str(path).endswith('.gz') else open
    try:
        with opener(access_path(path), 'rt', encoding='utf-8-sig') as handle:
            for index, event, _ in trace_records(handle, metadata=result['trace_metadata']):
                result['event_count'] += 1
                args = event.get('args') or {}
                if not isinstance(args, dict):
                    raise ValueError('trace args must be an object')
                keys.update(args.keys())
                match = HOST_CALL.search(str(event.get('name', '')).replace('\\', '/'))
                if not match or event.get('cat') != 'python_function' or event.get('ph') != 'X':
                    continue
                try:
                    start, duration = _ns(event.get('ts')), _ns(event.get('dur'))
                    if event.get('pid') is None or event.get('tid') is None:
                        raise ValueError('missing process/thread identity')
                except (ValueError, ArithmeticError):
                    result['invalid_call_count'] += 1
                    continue
                module, line, function = match.groups()
                row = dict(source_event_id=source['sha256'] + ':' + str(index), source_index=index,
                           module=module, function=function, source_line=int(line), pid=str(event['pid']),
                           tid=str(event['tid']), start_ns=start, end_ns=start+duration, duration_ns=duration,
                           python_id=args.get('Python id'), python_parent_id=args.get('Python parent id'),
                           scope='frontend_process', canonical_step_id=None, request_id=None)
                result['calls'].append(row)
                groups[module, function, row['pid'], row['tid']].append(row)
        for (module, function, pid, tid), calls in sorted(groups.items()):
            durations = [c['duration_ns'] for c in calls]
            result['rows'].append(dict(module=module, function=function, pid=pid, tid=tid, count=len(calls),
                inclusive_sum_ns=sum(durations), thread_union_ns=_union((c['start_ns'], c['end_ns']) for c in calls),
                mean_ns=sum(durations)/len(calls), min_ns=min(durations), max_ns=max(durations),
                start_ns=min(c['start_ns'] for c in calls), end_ns=max(c['end_ns'] for c in calls),
                scope='frontend_process', status='named_call_observation',
                source_event_ids_sample=[c['source_event_id'] for c in calls[:3]]))
        result['argument_keys'] = sorted(keys)
        result['status'] = 'partial' if result['invalid_call_count'] else 'available' if groups else 'no_matching_calls'
    except (OSError, UnicodeError, ValueError, EOFError) as exc:
        result.update(status='invalid', reason=str(exc), calls=[], rows=[])
    if file_info(path) != source:
        raise ValueError('Frontend trace changed during read: ' + str(path))
    return result


def _quoted(name):
    return '"' + name.replace('"', '""') + '"'


def read_database(path, kind):
    source = file_info(path)
    result = dict(source=source, kind=kind, scope='shared_capture' if kind == 'cluster_database' else 'rank_export',
                  status='available', tables=[], metadata={}, pmu=[], task_wait=[], task_groups=[],
                  expert_rows=[], rank_map=[], issues=[], semantics='export_scope_raw_fields_not_canonical_metrics')
    connection = None
    snapshot = None
    sidecars = []
    try:
        journal, wal = Path(str(path)+'-journal'), Path(str(path)+'-wal')
        if journal.exists() and journal.stat().st_size:
            raise ValueError('uncheckpointed_rollback_journal')
        if wal.exists():
            sidecars.append(file_info(wal))
        if wal.exists() and wal.stat().st_size:
            # Read a private DB+WAL copy. SQLite may create SHM files, but never
            # beside the user's original database. Committed WAL rows are kept.
            snapshot = tempfile.TemporaryDirectory(prefix='profiling-db-')
            copied = Path(snapshot.name)/'capture.db'
            shutil.copyfile(access_path(path), copied)
            shutil.copyfile(access_path(wal), Path(str(copied)+'-wal'))
            uri = copied.as_uri()+'?mode=ro'
        else:
            uri = Path(path).resolve().as_uri()+'?mode=ro&immutable=1'
        result['sidecars'] = sidecars
        connection = sqlite3.connect(uri, uri=True)
        connection.execute('PRAGMA query_only=ON')
        connection.execute('PRAGMA trusted_schema=OFF')
        connection.row_factory = sqlite3.Row
        names = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        columns = {}
        for name in names:
            fields = [r[1] for r in connection.execute('PRAGMA table_info('+_quoted(name)+')')]
            columns[name] = set(fields)
            count = connection.execute('SELECT COUNT(*) FROM '+_quoted(name)).fetchone()[0]
            result['tables'].append(dict(name=name, row_count=count, columns=fields, status='available' if count else 'empty'))
            if name in METADATA_TABLES or name in CLUSTER_TABLES or name == 'StepTraceTime':
                rows = [dict(r) for r in connection.execute('SELECT * FROM '+_quoted(name)+' LIMIT 10000')]
                result['metadata'][name] = dict(rows=rows, row_count=count, truncated=count>len(rows))
                if name in ('RANK_DEVICE_MAP', 'RankDeviceMap'):
                    result['rank_map'] = rows
                if name in ('ExpertHotspotInfo', 'ExpertDeploymentInfo'):
                    result['expert_rows'].extend(dict(table=name, **r) for r in rows)
        def has(table, fields):
            return set(fields) <= columns.get(table, set())
        if has('TASK_PMU_INFO', ('name', 'value', 'globalTaskId')) and has('STRING_IDS', ('id', 'value')):
            query = '''SELECT s.value AS field, COUNT(*) AS record_count,
                SUM(CASE WHEN typeof(p.value) IN ('integer','real') THEN 1 ELSE 0 END) AS numeric_count,
                SUM(CASE WHEN typeof(p.value) IN ('integer','real') THEN p.value END) AS raw_sum,
                MIN(CASE WHEN typeof(p.value) IN ('integer','real') THEN p.value END) AS raw_min,
                MAX(CASE WHEN typeof(p.value) IN ('integer','real') THEN p.value END) AS raw_max
                FROM TASK_PMU_INFO p LEFT JOIN STRING_IDS s ON p.name=s.id GROUP BY p.name ORDER BY p.name'''
            result['pmu'] = [dict(r) for r in connection.execute(query)]
            for row in result['pmu']:
                row.update(scope='rank_export', unit='raw_database_value', aggregation_semantics='unverified')
        if has('COMPUTE_TASK_INFO', ('name', 'waitNs', 'globalTaskId')) and has('STRING_IDS', ('id', 'value')):
            query = '''SELECT s.value AS name, COUNT(*) AS task_count,
                SUM(CASE WHEN typeof(c.waitNs) IN ('integer','real') AND c.waitNs>=0 THEN 1 ELSE 0 END) AS valid_count,
                SUM(CASE WHEN typeof(c.waitNs) IN ('integer','real') AND c.waitNs>=0 THEN c.waitNs END) AS wait_ns_sum,
                MAX(CASE WHEN typeof(c.waitNs) IN ('integer','real') AND c.waitNs>=0 THEN c.waitNs END) AS wait_ns_max
                FROM COMPUTE_TASK_INFO c LEFT JOIN STRING_IDS s ON c.name=s.id GROUP BY c.name ORDER BY c.name'''
            result['task_wait'] = [dict(r) for r in connection.execute(query)]
            for row in result['task_wait']:
                row.update(scope='rank_export', interpretation='exporter_waitNs_not_eliminable_or_host_wait')
        if has('TASK', ('deviceId', 'streamId', 'taskType', 'startNs', 'endNs')):
            result['task_groups'] = [dict(r) for r in connection.execute('''SELECT deviceId AS device_id,
                streamId AS stream_id, taskType AS task_type, COUNT(*) AS task_count,
                MIN(startNs) AS start_ns, MAX(endNs) AS end_ns FROM TASK
                GROUP BY deviceId,streamId,taskType ORDER BY deviceId,streamId,taskType''')]
        excluded = ('ENUM_', 'sqlite_', 'status_')
        result['runtime_data_tables'] = [n for n in names if not n.startswith(excluded) and
            any(k in n.lower() for k in ('memory', 'hbm', 'hccl', 'communication', 'mc2', 'expert'))]
        if any(isinstance(v, float) and not math.isfinite(v) for key in ('pmu','task_wait','task_groups') for row in result[key] for v in row.values()):
            raise ValueError('nonfinite_database_value')
    except (sqlite3.Error, ValueError) as exc:
        result.update(status='invalid', issues=[str(exc)], pmu=[], task_wait=[], task_groups=[], expert_rows=[], rank_map=[])
    finally:
        if connection:
            connection.close()
        if snapshot:
            snapshot.cleanup()
    if file_info(path) != source:
        raise ValueError('Profiler database changed during read: '+str(path))
    for sidecar in sidecars:
        if file_info(sidecar['path']) != sidecar:
            raise ValueError('Profiler database WAL changed during read: '+sidecar['path'])
    return result


def collect(profile, *, cache=None):
    cache = {} if cache is None else cache
    candidates = discover(profile)
    result = dict(schema_version=SCHEMA, profile=str(Path(profile).resolve()), policy=POLICY,
                  candidates=candidates, frontend=[], databases=[], raw_records=[], diagnostics=[], sources=[])
    for item in candidates:
        path, kind = Path(item['path']), item['kind']
        info = file_info(path)
        wal = Path(str(path)+'-wal')
        key = kind, info['path'], info['sha256'], file_info(wal)['sha256'] if kind.endswith('_database') and wal.exists() else None
        if key not in cache:
            if kind == 'frontend_trace':
                value = read_frontend(path)
            elif kind.endswith('_database'):
                value = read_database(path, kind)
            elif kind == 'parser_log':
                warnings = []
                with access_path(path).open(encoding='utf-8-sig', errors='replace') as handle:
                    for line, content in enumerate(handle, 1):
                        if any(word in content.upper() for word in ('WARNING', 'ERROR', 'FAILED')):
                            warnings.append(dict(line=line, message=content.strip()))
                value = dict(source=info, status='available', rows=warnings,
                             interpretation='parser_diagnostic_not_measurement')
            else:
                value = dict(source=info, status='opaque_raw', kind=kind,
                    reason='已发现原始 MC2 文件；缺少已核验的二进制 schema/解析器，不推导传输字节或带宽',
                    communication_bytes=None)
            cache[key] = value
        value = deepcopy(cache[key])
        target = 'frontend' if kind == 'frontend_trace' else 'databases' if kind.endswith('_database') else 'diagnostics' if kind == 'parser_log' else 'raw_records'
        result[target].append(value)
        result['sources'].append(info)
        result['sources'].extend(value.get('sidecars', []))
    # Check the rank identity against original profiler metadata, not directory text.
    infos = list(Path(profile).parent.glob('profiler_info_*.json')) if Path(profile).name == 'ASCEND_PROFILER_OUTPUT' else []
    if len(infos) == 1:
        source = file_info(infos[0]); result['sources'].append(source)
        try:
            expected = json.loads(infos[0].read_text(encoding='utf-8-sig')).get('rank_id')
            for database in result['databases']:
                if database['kind'] != 'profiler_database':
                    continue
                ranks = {str(row.get('rankId')) for row in database['rank_map']}
                database['identity_status'] = 'metadata_rank_match' if expected is not None and ranks == {str(expected)} else 'unconfirmed'
                if expected is not None and ranks and ranks != {str(expected)}:
                    database.update(status='identity_conflict', pmu=[], task_wait=[], task_groups=[], expert_rows=[])
        except (ValueError, AttributeError):
            result['identity_issue'] = 'profiler_info_invalid'
    result['status'] = 'available' if candidates else 'not_collected'
    verify(result)
    return result


def verify(bundle):
    for source in bundle.get('sources', []):
        if file_info(source['path']) != source:
            raise ValueError('Capture evidence changed: '+source['path'])
    if bundle.get('profile') and discover(bundle['profile']) != bundle.get('candidates'):
        raise ValueError('Capture evidence inventory changed during analysis')


def compact(bundle):
    """Retain all summary rows but keep call-level evidence in the companion CSV."""
    return {**bundle, 'frontend': [{k: v for k, v in item.items() if k != 'calls'} for item in bundle.get('frontend', [])]}


def ledger(bundle):
    front = [r for f in bundle.get('frontend', []) for r in f.get('rows', []) if r['module']=='detokenizer']
    dbs = bundle.get('databases', [])
    experts = [t for d in dbs for t in d.get('tables', []) if t['name'] in ('ExpertHotspotInfo', 'ExpertDeploymentInfo')]
    return [
        dict(metric='前端 Detokenizer 命名调用', status='partial' if front else 'scope_not_covered',
             reason='已有前端进程调用统计；无请求/Step 关联' if front else '未找到有效的前端反分词命名调用',
             next_action='独立查看前端采集窗口；调用数不等于 token 或请求数，不均摊到 Step'),
        dict(metric='专家热点 / 部署记录', status='empty' if experts and not any(t['row_count'] for t in experts) else 'scope_unconfirmed' if experts else 'not_collected',
             reason='数据库表行数：'+', '.join(t['name']+'='+str(t['row_count']) for t in experts) if experts else '未发现对应已导出数据表',
             next_action='仅对有行的数据核验 Rank、层与统计窗口；空表不表示均匀路由'),
        dict(metric='数据库 PMU / waitNs', status='partial' if any(d.get('pmu') or d.get('task_wait') for d in dbs) else 'not_collected',
             reason='原导出范围字段汇总；不是共同有效 Step 指标，也不证明整卡利用率或可消除等待',
             next_action='与 CSV 重叠的来源不要累加；核验计数器及 waitNs 的版本语义'),
        dict(metric='MC2 原始记录解析', status='unsupported_schema' if bundle.get('raw_records') else 'not_collected',
             reason='原始文件存在，已记录大小与 SHA256；当前未核验二进制格式' if bundle.get('raw_records') else '未发现同目录原始 MC2 文件',
             next_action='使用匹配采集版本的解析器；不能从文件大小、缓冲区容量推算通信字节'),
    ]


def export(bundle, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    (directory/'capture_sources.json').write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')
    tables = defaultdict(list)
    for item in bundle.get('frontend', []):
        for name, rows in [('frontend_calls', item.get('calls', [])), ('frontend_summary', item['rows'])]:
            tables[name].extend(dict(source_sha256=item['source']['sha256'], **row) for row in rows)
    for item in bundle.get('databases', []):
        for name, key in [('database_tables','tables'), ('database_pmu','pmu'), ('database_task_wait','task_wait'), ('database_task_groups','task_groups'), ('expert_records','expert_rows')]:
            tables[name].extend(dict(source_sha256=item['source']['sha256'], **row) for row in item.get(key, []))
    tables['capture_missing_data'] = ledger(bundle)
    for name in ['frontend_calls','frontend_summary','database_tables','database_pmu','database_task_wait','database_task_groups','expert_records','capture_missing_data']:
        rows = tables[name]
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ['status']
        with (directory/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v for k,v in row.items()} for row in rows)


def analyze(root, output):
    """Explicit raw-source pass, independent of model/hardware assumptions."""
    from .inventory import inventory
    from .capture_sources_html import render
    found = inventory(root)['candidates']
    if not found:
        raise ValueError('No profiling export directories found')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be absent or empty')
    root = Path(root).resolve(); output = output.resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError('Input and output must be separate')
    cache, reports, shared = {}, [], {}
    for index, item in enumerate(found):
        print('Reading capture sources '+str(index+1)+' / '+str(len(found))+'...', flush=True)
        bundle = collect(item['directory'], cache=cache)
        for f in bundle['frontend']:
            shared.setdefault(f['source']['sha256'], f)
        export(bundle, output/str(index))
        reports.append(dict(index=index, **compact(bundle)))
    data = dict(schema_version=SCHEMA, policy=POLICY, profiles=reports,
                unique_frontend_source_count=len(shared), frontend_sources=[{k:v for k,v in f.items() if k!='calls'} for f in shared.values()])
    (output/'capture_sources.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    render(data, output/'capture_sources.html')
    return data
