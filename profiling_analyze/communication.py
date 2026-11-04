import html
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from .io import load_trace
from .attribution import build_associations, export_associations
from .step_statistics import export_step_communication

from .stages import interval_union_ns, ns, require, us, write_csv


from .communication_rules import CATEGORIES, COMMUNICATION, COLLECTIVE, load_config


def classify(event, config=None):
    return load_config(config).match(event).category


def partition(records, windows, config=None):
    included = load_config(config).include_categories
    changes = defaultdict(Counter)
    for left, right in windows:
        changes[left]["window"] += 1
        changes[right]["window"] -= 1
    for record in records:
        changes[record["start"]][record["category"]] += 1
        changes[record["end"]][record["category"]] -= 1
    active = Counter()
    totals = Counter()
    segments = []
    previous = None
    for timestamp, delta in sorted(changes.items()):
        if previous is not None and active["window"] > 0 and timestamp > previous:
            duration = timestamp - previous
            comm_count = sum(active[category] for category in included)
            compute = active["compute"] > 0
            state = "overlap" if comm_count and compute else "communication_only" if comm_count else "compute_only" if compute else "other"
            totals[state] += duration
            totals["window"] += duration
            if comm_count:
                totals["communication_union"] += duration
                totals["communication_sum"] += duration * comm_count
            if comm_count > 1:
                totals["communication_concurrent"] += duration
            for category in CATEGORIES:
                if active[category] > 0:
                    totals[category + "_union"] += duration
            if any(active[category] > 0 for category in included if category != "fused_communication"):
                totals["nonfused_observed_union"] += duration
            segments.append((previous, timestamp, state))
        active.update(delta)
        previous = timestamp
    return totals, segments


def build_windows(events):
    def select(fragment, suffix):
        return sorted((event for event in events if event.get("ph") == "X" and fragment in event.get("name", "") and event["name"].endswith(suffix)), key=lambda event: ns(event["ts"]))

    executions = select("model_runner_v1.py(", ": execute_model")
    samples = select("model_runner_v1.py(", ": sample_tokens")
    outputs = select("gpu_model_runner.py(", ": get_output")
    require(executions and len(executions) == len(samples) == len(outputs), "Cannot infer FIFO rounds: execute/sample/get_output counts differ or are empty")
    require(len({(event["pid"], event["tid"]) for event in executions}) == 1, "Multiple runner threads; explicit request IDs required")
    require(len({(event["pid"], event["tid"]) for event in outputs}) == 1, "Multiple output threads; FIFO pairing is ambiguous")
    require({(event["pid"], event["tid"]) for event in samples} == {(event["pid"], event["tid"]) for event in executions}, "Sampling must use the runner thread; FIFO pairing is ambiguous")
    windows = []
    for index, (execution, sample, output) in enumerate(zip(executions, samples, outputs)):
        start = ns(execution["ts"])
        sample_start = ns(sample["ts"])
        sample_end = sample_start + ns(sample["dur"])
        output_start = ns(output["ts"])
        end = output_start + ns(output["dur"])
        require(execution["pid"] == sample["pid"] == output["pid"], "Cross-process FIFO pairing rejected")
        require(start + ns(execution["dur"]) <= sample_start <= sample_end <= output_start < end, "FIFO ordering check failed")
        if index + 1 < len(executions):
            require(sample_end <= ns(executions[index + 1]["ts"]), "Multiple executions before sampling; FIFO pairing rejected")
        windows.append((start, end))
    return windows


def report(directory, rows, records, windows, origin, metadata, config=None):
    config = load_config(config)
    included_text = '、'.join(category for category in CATEGORIES if category in config.include_categories) or '无'
    excluded_text = '、'.join(category for category in CATEGORIES if category not in config.include_categories) or '无'
    colors = {"communication_only": "#cf6042", "overlap": "#855bb0", "compute_only": "#348c85", "other": "#dde2e5"}
    labels = {"communication_only": "仅通信相关", "overlap": "通信与独立计算重叠", "compute_only": "仅独立计算", "other": "其余时间", "device_collective": "设备集合通信／点对点通信", "fused_communication": "通算融合算子", "host_gloo": "主机 Gloo 通信", "device_copy_unknown": "设备拷贝（方向未确认）", "host_collective_candidate": "主机集合通信候选调用", "compute": "独立设备计算"}
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Communication coverage</title><style>body{font:14px Segoe UI,sans-serif;margin:24px;color:#242c30;background:#f5f7f8}h1{font-size:26px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.bar{display:flex;width:100%;height:22px}.track{position:relative;height:24px;background:#edf0f2;margin:4px 0}.event{position:absolute;height:18px;top:3px;min-width:1px}summary{cursor:pointer;padding:10px 0}.scroll{overflow:auto}p{max-width:1100px;line-height:1.6}</style><h1>Communication coverage per inferred round</h1>']
    parts.append('<style>body{overflow-wrap:anywhere}pre{max-width:100%;overflow-wrap:anywhere}.track{overflow:hidden}.scroll{max-width:100%}table{min-width:850px;overflow-wrap:normal}td,th{white-space:nowrap}</style>')
    parts[0] = parts[0].replace('lang="en"', 'lang="zh-CN"').replace('Communication coverage per inferred round', '逐轮通信相关时间与重叠分析（推定轮次）').replace('Communication coverage', '通信时间与重叠分析')
    parts.append('<p><strong>FIFO 窗口覆盖（兼容视图）：</strong><a href="step_communication_report.html">查看逐 step 通信统计</a>。本页使用窗口编号 round_id；逐 step 报告使用 canonical cpu_step_id。</p>')
    parts.append('<p>窗口起点是 runner.execute_model 开始，终点是按 FIFO 顺序配对的 get_output 返回。本页统计窗口内的活动覆盖；事件与 token 的因果归属、token 数量及主机/设备时钟校准仍待核验。融合算子包含本地计算，Gloo 区间可能包含主机等待。灰色表示纳入的通信和独立计算之外的时间，其中可能包含排除类别，设备是否空闲需另行判断。</p>')
    parts.append('<p>' + ' &nbsp; '.join(f'<span style="color:{color}">&#9632;</span> {labels[state]}' for state, color in colors.items()) + '</p>')
    parts.append('<div class="scroll"><table><tr><th>轮次</th><th>窗口耗时（ms）</th><th>通信相关占整轮（%）</th><th>通信与计算重叠占整轮（%）</th><th>互斥时间分区</th></tr>')
    for row in rows:
        bar = ''.join(f'<span title="{labels[state]}: {row[state + "_pct"]:.3f}%" style="width:{row[state + "_pct"]}%;background:{color}"></span>' for state, color in colors.items())
        round_label = '全局去重汇总' if row['round_id'] == 'ALL_UNIQUE_WINDOWS' else row['round_id'].replace('round_', '轮次 ')
        parts.append(f'<tr><td>{round_label}</td><td>{row["window_us"] / 1000:.3f}</td><td>{row["communication_related_pct"]:.3f}</td><td>{row["overlap_pct"]:.3f}</td><td style="min-width:260px;width:45%"><div class="bar">{bar}</div></td></tr>')
    parts.append('</table></div><h2>逐轮时间线</h2>')
    lane_colors = dict(zip(CATEGORIES, ("#bb4f31", "#dd9361", "#426ba5", "#6d7a85", "#a5aeb5")))
    for index, (left, right) in enumerate(windows):
        parts.append(f'<details><summary>轮次 {index:03d}：{us(right-left)/1000:.3f} ms</summary>')
        totals, segments = partition(records, [(left, right)], config)
        parts.append('<div>互斥时间分区</div><div class="track">')
        for start, end, state in segments:
            parts.append(f'<span class="event" title="{labels[state]}：轮内起点 +{us(start-left):.3f} 微秒，耗时 {us(end-start):.3f} 微秒" style="left:{100*(start-left)/(right-left)}%;width:{100*(end-start)/(right-left)}%;background:{colors[state]}"></span>')
        parts.append('</div>')
        for category in CATEGORIES:
            selected = [record for record in records if record["category"] == category and record["start"] < right and record["end"] > left]
            if not selected:
                continue
            for lane in sorted({(str(record["pid"]), str(record["tid"])) for record in selected}):
                status = '计入通信相关总计' if category in config.include_categories else '不计入通信相关总计'
                parts.append(f'<div>{labels[category]}（{status}） / 进程 {html.escape(lane[0])} / 执行流或线程 {html.escape(lane[1])}</div><div class="track">')
                for record in selected:
                    if (str(record["pid"]), str(record["tid"])) != lane:
                        continue
                    start, end = max(left, record["start"]), min(right, record["end"])
                    title = html.escape(f'{record["name"]} | 轮内起点 +{us(start-left):.3f} 微秒 | 耗时 {us(end-start):.3f} 微秒', quote=True)
                    parts.append(f'<span class="event" title="{title}" style="left:{100*(start-left)/(right-left)}%;width:{100*(end-start)/(right-left)}%;background:{lane_colors[category]}"></span>')
                parts.append('</div>')
        parts.append('</details>')
    descriptions = {
        '数据来源': metadata['profile'],
        '时间原点（纳秒）': metadata['origin_timestamp_ns'],
        '推定轮次数': metadata['round_count'],
        '已识别事件数量': '；'.join(f'{labels.get(category, category)}：{count}' for category, count in metadata['event_counts'].items()),
        '轮次边界': 'runner.execute_model 开始至 FIFO 配对的 get_output 返回；数量与顺序检查通过，但没有对象标识，尚未验证请求级对应关系。',
        'token 数量': '尚未验证，不能将统计结果直接解释为每个实际接受 token 的成本。',
        '时钟对齐': '主机与设备时钟对齐尚未验证，未对时间戳进行修正。',
        '统计范围': f'仅包含已观测并识别的事件。计入通信相关总计：{included_text}。排除类别：{excluded_text}。排除类别仍保留分类，不转为计算。未识别到设备集合通信不代表不存在通信。普通 BroadcastTo 不等于跨卡广播。MEMCPY 方向未确认，主机候选调用不证明设备通信。',
                '汇总规则': '全局去重汇总对所有轮次窗口取并集，而非直接相加，因为轮次窗口可能重叠。计算仅包含已识别的独立设备计算任务。nonfused_observed_union 为本次纳入类别中除融合类别外的并集，不代表纯网络时间。',
                '配置 SHA-256': config.config_hash,
        '解释限制': '这些结果不是纯网络传输时间，也不能直接推导关键路径加速比例。融合算子包含计算，Gloo 区间可能包含同步等待。本地源码版本尚未确认与采集时完全一致。',
    }
    parts.append('<h2>统计口径与限制说明</h2><p>以下是统计范围与可信度说明，不是程序报错，也不是通信被计算掩盖的情况。</p><dl>')
    for label, value in descriptions.items():
        parts.append(f'<dt><strong>{html.escape(label)}</strong></dt><dd style="margin:6px 0 16px;line-height:1.6">{html.escape(str(value))}</dd>')
    parts.append('</dl></html>')
    (directory / 'communication_report.html').write_text(''.join(parts), encoding='utf-8')


def analyze(profile, directory, config=None, *, associations=None, events=None):
    config = load_config(config)
    events = load_trace(profile / 'trace_view.json') if events is None else events
    associations = build_associations(events) if associations is None else associations
    step_metadata = export_step_communication(directory, events, associations, config)
    association_valid = step_metadata['status'] == 'available'
    if association_valid:
        export_associations(associations, directory)
    association_by_index = {row['source_index']: row for row in associations['events']} if association_valid else {}
    association_info = associations if isinstance(associations, dict) else {}
    causal_rows = []
    for index, association in association_by_index.items():
        match = config.match(events[index])
        if match.category is not None and match.category != 'compute':
            causal_rows.append(dict(source_event_id=association['event_id'], category=match.category,
                                    cpu_step_ids=';'.join(association['cpu_step_ids']),
                                    device_forward_ids=';'.join(association['device_forward_ids']),
                                    association_confidence=association['association_confidence'],
                                    duration_us=us(association['end_ns']-association['start_ns']),
                                    included_in_related=match.category in config.include_categories,
                                    scope='whole_device_event_not_fifo_coverage'))
    write_csv(directory / 'communication_attribution.csv', causal_rows, list(causal_rows[0]) if causal_rows else ['source_event_id'])
    try:
        windows = build_windows(events)
    except ValueError as exc:
        metadata = dict(legacy_fifo_status='unavailable', legacy_fifo_reason=str(exc),
                        causal_attribution='step_attribution.json', trace_digest=association_info.get('trace_digest'),
                        canonical_report='step_communication_report.html', canonical_statistics_status=step_metadata['status'],
                        canonical_statistics_metadata='step_communication_metadata.json',
                        effective_config=config.snapshot, config_hash=config.config_hash)
        (directory / 'communication_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (directory / 'communication_report.html').write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>旧 FIFO 覆盖不可用</title>'
            '<h1>旧 FIFO 窗口覆盖不可用</h1><p>' + html.escape(str(exc)) + '</p>'
            '<p><a href="step_communication_report.html">查看统一 CPU step 通信统计</a>；'
            '设备关联统计不依赖 FIFO 输出配对。</p></html>', encoding='utf-8')
        return
    origin = windows[0][0]
    records = []
    seen = set()
    rule_hits = dict.fromkeys(config.rule_ids, 0)
    unclassified_count = 0
    unclassified_names = Counter()
    unclassified_overflow = 0
    for index, event in enumerate(events):
        if event.get('ph') != 'X' or 'dur' not in event:
            continue
        start = ns(event['ts'])
        end = start + ns(event['dur'])
        if end <= start:
            continue
        match = config.match(event)
        category = match.category
        if category is None:
            unclassified_count += 1
            # Bounded first-seen name-prefix sample, not an unbounded per-name index.
            name = event['name'][:256]
            if name in unclassified_names or len(unclassified_names) < 100:
                unclassified_names[name] += 1
            else:
                unclassified_overflow += 1
            continue
        rule_hits[match.matched_rule_id] += 1
        identity = (event['pid'], event['tid'], event['name'], start, end, category)
        if identity in seen:
            continue
        seen.add(identity)
        records.append(dict(event_id=index, name=event['name'], pid=event['pid'], tid=event['tid'], start=start, end=end, category=category, matched_rule_id=match.matched_rule_id, rule_source=match.rule_source, exclusion_reason=match.exclusion_reason))
    details = []
    summaries = []
    for index, window_set in enumerate([[window] for window in windows] + [windows]):
        round_id = f'round_{index:03d}' if index < len(windows) else 'ALL_UNIQUE_WINDOWS'
        totals, segments = partition(records, window_set, config)
        duration = totals['window']
        require(duration == interval_union_ns(window_set), 'Window union mismatch')
        require(sum(totals[state] for state in ('communication_only', 'overlap', 'compute_only', 'other')) == duration, 'Partition mismatch')
        row = dict(round_id=round_id, boundary_quality='fifo_inferred_not_request_correlated', token_count='', scope='temporal_coverage_not_token_attribution', window_us=us(duration), start_us=us(min(left for left, right in window_set)-origin), end_us=us(max(right for left, right in window_set)-origin))
        for field in ('communication_sum', 'communication_union', 'communication_concurrent', 'nonfused_observed_union', 'communication_only', 'overlap', 'compute_only', 'other'):
            row[field + '_us'] = us(totals[field])
        row['duplicate_coverage_us'] = us(totals['communication_sum']-totals['communication_union'])
        row['communication_related_pct'] = round(100*totals['communication_union']/duration, 6)
        for state in ('communication_only', 'overlap', 'compute_only', 'other'):
            row[state + '_pct'] = round(100*totals[state]/duration, 6)
        for category in CATEGORIES:
            row[category + '_union_us'] = us(totals[category + '_union'])
        row['pure_network_pct'] = ''
        summaries.append(row)
        if index == len(windows):
            continue
        left, right = window_set[0]
        for record in records:
            if record['category'] == 'compute' or record['start'] >= right or record['end'] <= left:
                continue
            start, end = max(left, record['start']), min(right, record['end'])
            shared = sum(record['start'] < stop and record['end'] > begin for begin, stop in windows)
            compute_overlap = sum(max(0, min(end, stop)-max(start, begin)) for begin, stop, state in segments if state in ('overlap', 'compute_only'))
            details.append(dict(round_id=round_id, event_id=record['event_id'], category=record['category'], name=record['name'], pid=record['pid'], stream_or_thread=record['tid'], start_us=us(record['start']-origin), end_us=us(record['end']-origin), duration_us=us(record['end']-record['start']), in_window_us=us(end-start), overlap_with_independent_compute_us=us(compute_overlap), intersecting_rounds=shared, included_in_related=record['category'] in config.include_categories, attribution='temporal_only', boundary_quality=row['boundary_quality'], matched_rule_id=record['matched_rule_id'], rule_source=record['rule_source'], exclusion_reason=record['exclusion_reason']))
    metadata = dict(profile=str(profile), origin_timestamp_ns=origin, round_count=len(windows), event_counts=dict(Counter(record['category'] for record in records)), boundary='runner.execute_model start -> FIFO get_output return; count/order checks passed, object identity not available', token_count='unverified; do not interpret as per accepted token cost', clocks='host/device alignment unverified; no timestamp correction applied', limitations='No pure network or critical-path speedup claim. Fused kernels include compute and Gloo spans may include synchronization. This local source snapshot is not verified identical to the profiled revision.')
    metadata.update(
        effective_config=config.snapshot, config_hash=config.config_hash,
        config_hash_algorithm='sha256', rule_hit_counts=rule_hits,
        rule_hit_scope='Positive-duration X events across entire trace before deduplication and window clipping; first winning rule only',
        unclassified_event_count=unclassified_count,
        unclassified_name_summary=[dict(name_prefix=name, event_count=count) for name, count in unclassified_names.items()],
        unclassified_name_summary_limit=100, unclassified_name_prefix_limit=256,
        unclassified_name_summary_overflow_events=unclassified_overflow,
        unclassified_name_summary_scope='First 100 distinct 256-character prefixes; counts merge identical prefixes; not top-N; same event scope as rule_hit_counts',
        coverage='Observed events only; absent device collectives do not prove absent communication. Included categories: ' + ', '.join(config.snapshot['include_categories']) + '. Excluded categories retain their classification; MEMCPY direction remains unresolved and host candidates do not prove device communication.',
        aggregation='ALL_UNIQUE_WINDOWS uses union of round windows, not sum. Related total uses effective_config.include_categories; nonfused_observed_union excludes fused_communication from that set. Compute includes only identified independent device compute tasks.',
    )
    metadata.update(legacy_fifo_status='available_inferred_coverage_only', causal_attribution='step_attribution.json',
                    trace_digest=association_info.get('trace_digest'), round_ids_are_cpu_or_device_ids=False,
                    canonical_report='step_communication_report.html', canonical_statistics_status=step_metadata['status'],
                    canonical_statistics_metadata='step_communication_metadata.json')
    for row in details:
        association = association_by_index.get(row['event_id'], {})
        row.update(source_event_id=f"{association_info.get('rank_id', 'local')}:event:{row['event_id']}",
                   cpu_step_ids=';'.join(association.get('cpu_step_ids', [])),
                   device_forward_ids=';'.join(association.get('device_forward_ids', [])),
                   causal_association=association.get('association_confidence', 'unknown'))
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / 'communication_details.csv', details, list(details[0]) if details else ['round_id', 'event_id', 'category', 'included_in_related', 'matched_rule_id', 'rule_source', 'exclusion_reason'])
    write_csv(directory / 'communication_summary.csv', summaries, list(summaries[0]))
    (directory / 'communication_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    report(directory, summaries, records, windows, origin, metadata, config)
    print(json.dumps(dict(output=str(directory), detail_rows=len(details), summary_rows=len(summaries), aggregate=summaries[-1], metadata=metadata), indent=2))
