"""Canonical step statistics: whole associated events, never FIFO-clipped time.

Device coverage is partitioned per rank/device pid (a conservative clock domain).
Top shares use only validated, unique stage kernels, not the whole trace workload.
"""
import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .attribution import bounds, union
from .communication_rules import CATEGORIES, load_config


UNIQUE_QUALITIES = frozenset(("evidence_linked", "inferred"))
SIGNATURE_FIELDS = ("name", "stream_id", "input_shapes", "input_dtypes", "output_shapes",
                    "output_dtypes", "input_formats", "output_formats", "accelerator_core")
PARTITIONS = ("communication_only", "overlap", "compute_only", "other")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":"), default=str).encode()).hexdigest()


def _us(value):
    return round(value / 1000, 6) if value is not None else None


def _ns(value):
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("nonfinite duration/timestamp")
    return int(number * 1000)


def _csv(directory, filename, rows, default):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or list(default)
    with (directory / filename).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def _json(directory, filename, value):
    (directory / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def validate_model(model, events=None):
    """Fail closed on malformed/stale identity tables; do not trust CSV step IDs."""
    if not isinstance(model, dict) or model.get("schema_version") != 1:
        raise ValueError("missing_or_unsupported_association_artifact")
    if not isinstance(model.get("metadata"), dict) or model["metadata"].get("association_rules_version") != 2:
        raise ValueError("legacy_association_rules_require_rebuild_v2")
    for key in ("steps", "events", "forwards", "association_chains", "flow_links", "issues", "missing_evidence"):
        if not isinstance(model.get(key), list) or not all(isinstance(row, dict) for row in model[key]):
            raise ValueError("malformed_association_table:" + key)
    if not isinstance(model.get("rank_id"), str) or not isinstance(model.get("trace_digest"), str):
        raise ValueError("missing_rank_or_trace_digest")
    tables = []
    for key, field in (("steps", "cpu_step_id"), ("events", "event_id"), ("forwards", "device_forward_id")):
        table = {}
        for row in model[key]:
            ident = row.get(field)
            if not isinstance(ident, str) or not ident or ident in table:
                raise ValueError("duplicate_or_invalid_identity:" + field)
            table[ident] = row
        tables.append(table)
    steps, device_events, forwards = tables
    indices = set()
    for ident, row in device_events.items():
        index = row.get("source_index")
        if type(index) is not int or index < 0 or index in indices or ident != f"{model['rank_id']}:event:{index}":
            raise ValueError("conflicting_source_event_identity")
        indices.add(index)
        if any(type(row.get(key)) is not int for key in ("start_ns", "end_ns")) or row["end_ns"] < row["start_ns"]:
            raise ValueError("invalid_device_interval")
        if not all(key in row for key in ("name", "pid", "stream", "association_confidence")):
            raise ValueError("missing_device_identity_fields")
        for field, referenced in (("cpu_step_ids", steps), ("device_forward_ids", forwards)):
            ids = row.get(field)
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids) or len(ids) != len(set(ids)) or any(item not in referenced for item in ids):
                raise ValueError("invalid_association_reference:" + field)
        if events is not None:
            if index >= len(events):
                raise ValueError("source_event_outside_trace")
            source = events[index]
            if (source.get("ph") != "X" or "Physic Stream Id" not in source.get("args", {})
                    or bounds(source) != (row["start_ns"], row["end_ns"])
                    or source.get("name") != row["name"] or source.get("pid") != row["pid"]
                    or str(source["args"]["Physic Stream Id"]) != str(row["stream"])):
                raise ValueError("source_event_identity_mismatch")
    forward_members = {}
    for ident, forward in forwards.items():
        members = forward.get("member_event_ids")
        if not isinstance(members, list) or any(not isinstance(item, str) for item in members) or len(members) != len(set(members)):
            raise ValueError("invalid_forward_members")
        forward_members[ident] = set(members)
        if any(item not in device_events or ident not in device_events[item]["device_forward_ids"] for item in members):
            raise ValueError("forward_event_membership_mismatch")
        if forward.get("member_indices") != [device_events[item]["source_index"] for item in members]:
            raise ValueError("forward_source_indices_mismatch")
    for ident, event in device_events.items():
        if any(ident not in forward_members[fid] for fid in event["device_forward_ids"]):
            raise ValueError("event_forward_membership_mismatch")
    step_indices = set()
    for step in steps.values():
        index = step.get("source_index")
        if (type(index) is not int or index < 0 or index in step_indices or index in indices
                or step.get("source_event_id") != f"{model['rank_id']}:event:{index}"
                or any(type(step.get(key)) is not int for key in ("execute_start_ns", "execute_end_ns"))
                or step["execute_end_ns"] < step["execute_start_ns"]):
            raise ValueError("invalid_cpu_step_identity_or_interval")
        step_indices.add(index)
        if events is not None:
            if index >= len(events) or bounds(events[index]) != (step["execute_start_ns"], step["execute_end_ns"]):
                raise ValueError("cpu_step_source_mismatch")
            source = events[index]
            if source.get("pid") != step.get("pid") or source.get("tid") != step.get("tid") or "model_runner_v1.py(" not in source.get("name", "") or not source["name"].endswith(": execute_model"):
                raise ValueError("cpu_step_source_mismatch")
    if events is not None:
        actual = hashlib.sha256()
        observed_devices = set()
        for index, event in enumerate(events):
            if event.get("ph") in ("X", "s", "f", "t"):
                actual.update(json.dumps([index, event], sort_keys=True, default=str, separators=(",", ":")).encode())
            if event.get('ph') == 'X' and 'Physic Stream Id' in event.get('args', {}):
                observed_devices.add(index)
        if actual.hexdigest() != model["trace_digest"]:
            raise ValueError("association_trace_digest_mismatch")
        if indices != observed_devices:
            raise ValueError("association_device_coverage_mismatch")
    return steps, device_events, forwards


def _uniform(values, default="unknown", mixed="mixed"):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else mixed if values else default


def canonical_semantics(steps, forwards, step_ids=(), forward_ids=()):
    """Read exact canonical identities; semantic proof never upgrades membership."""
    step_rows = [steps.get(sid, {}) for sid in set(step_ids)]
    forward_rows = [forwards.get(fid, {}) for fid in set(forward_ids)]
    if not step_rows:
        step_rows = [steps.get(sid, {}) for sid in {sid for row in forward_rows for sid in row.get("cpu_step_ids", [])}]
    phase_rows = step_rows or forward_rows
    return dict(phase=_uniform(row.get("phase", "unknown") for row in phase_rows),
                phase_evidence=_uniform(row.get("phase_evidence", "unknown") for row in phase_rows),
                execution_contract=_uniform(row.get("execution_contract", "unknown") for row in step_rows),
                request_phase=_uniform(row.get("request_phase", "unknown") for row in step_rows),
                role=_uniform(row.get("role", "unknown") for row in forward_rows),
                semantic_role=_uniform(row.get("semantic_role", "unknown") for row in forward_rows),
                role_verified=bool(forward_rows) and all(row.get("role_verified") is True for row in forward_rows),
                role_verification_scope=_uniform(row.get("role_verification_scope", "unknown") for row in forward_rows),
                role_evidence=";".join(sorted({row.get("role_evidence", "unknown") for row in forward_rows})) or "unknown")


def _identity_rows(model, table, key):
    rows = model.get(table)
    return {row[key]: row for row in rows if isinstance(row, dict) and isinstance(row.get(key), str)} if isinstance(rows, list) else {}


def runtime_confirmation_summary(model):
    steps = list(_identity_rows(model, "steps", "cpu_step_id").values())
    forwards = list(_identity_rows(model, "forwards", "device_forward_id").values())
    confirmed = [row["cpu_step_id"] for row in steps
                 if row.get("execution_contract") == "source_confirmed_trace_matched"]
    verified = [row["device_forward_id"] for row in forwards if row.get("role_verified") is True]
    runtime = model.get("runtime_evidence")
    return dict(runtime_evidence_present=isinstance(runtime, dict),
                source_authority=runtime.get("source_authority", "unknown") if isinstance(runtime, dict) else "unknown",
                source_confirmed_step_ids=confirmed, source_confirmed_step_count=len(confirmed),
                step_count=len(steps), verified_forward_ids=verified, verified_forward_count=len(verified),
                forward_count=len(forwards), scope="source_execution_path_and_model_role_only_not_membership_completeness_or_clock")


def _metadata(model, scope):
    model_metadata = model.get("metadata") if isinstance(model.get("metadata"), dict) else {}
    steps = _identity_rows(model, "steps", "cpu_step_id")
    forwards = _identity_rows(model, "forwards", "device_forward_id")
    semantics = canonical_semantics(steps, forwards, steps, forwards)
    if semantics["phase"] == "mixed":
        semantics["phase"] = "per_step"
    return dict(schema_version=1, scope=scope, status="available", unavailable_reason="",
                association_artifact="step_attribution.json", association_digest=_digest(model),
                association_digest_algorithm="sha256_canonical_json", trace_digest=model.get("trace_digest"),
                association_rules_version=model_metadata.get("association_rules_version"),
                clock_policy="rank_and_device_pid_separate_with_explicit_device_id_when_present; no_host_device_or_cross_device_coverage",
                completeness="partial_observation_not_certified", **semantics,
                phase_counts=dict(Counter(row.get("phase", "unknown") for row in steps.values())),
                runtime_source_confirmation=runtime_confirmation_summary(model),
                runtime_evidence=model.get("runtime_evidence"),
                request_or_token_metrics="not_available_no_request_or_token_claims")


def _owner(row):
    owners = row.get("cpu_step_ids", [])
    if len(owners) == 1 and row.get("association_confidence") in UNIQUE_QUALITIES:
        return owners[0], ""
    return None, "shared_or_conflicting_owner" if len(owners) > 1 or row.get("association_confidence") == "conflict" else "unknown_or_unverified_owner"


def _clock_id(rank, event, domain):
    clock = f"{rank}:{domain}:pid:{event.get('pid')}"
    if domain == "device":
        args = event.get("args", {})
        device = next((args[key] for key in ("Device Id", "Device ID", "device_id") if key in args), None)
        if device is not None:
            clock += ":device:" + str(device)
    return clock


def _host_contexts(events, model):
    contexts = defaultdict(list)
    for step in model["steps"]:
        contexts[(step["pid"], step["tid"])].append((step["source_index"], step["cpu_step_id"], "host_execute_thread_context_inferred"))
    for chain in model["association_chains"]:
        owners, indices = chain.get("cpu_step_ids", []), chain.get("source_indices", [])
        if len(owners) != 1 or chain.get("quality") not in UNIQUE_QUALITIES:
            continue
        position = 1 if chain.get("kind") == "execute_sample_state" else 3 if chain.get("kind") == "queue_submission" else None
        if position is None or len(indices) <= position:
            continue
        index = indices[position]
        if type(index) is int and 0 <= index < len(events):
            event = events[index]
            contexts[(event.get("pid"), event.get("tid"))].append((index, owners[0], "host_" + chain["kind"] + "_context_inferred"))
    return contexts


def export_step_communication(directory, events, model, config=None):
    """Export canonical device coverage and separate, full-event host statistics."""
    from .communication import partition
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(config)
    metadata = _metadata(model if isinstance(model, dict) else {}, "unique_associated_whole_device_events_and_separate_host_context_events")
    metadata.update(effective_config=config.snapshot, config_hash=config.config_hash,
                    denominator="device: associated_event_span_per_step_per_device_clock; ALL: union_of_those_spans",
                    missing_policy="no_associated_events => blank_time_and_percent; observed_scope_without_matching_category => measured_zero",
                    host_policy="whole_event_containment_in_unique_same_pid_tid_execute_sample_or_queue_context; inferred_not_request_identity; no_device_overlap",
                    all_step_policy="unique_source_event_id_once_per_clock; union_step_spans_not_sum_of_step_coverage")
    details, summaries = [], []
    try:
        steps, device_events, forwards = validate_model(model, events)
    except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
        metadata.update(status="unavailable", unavailable_reason=str(exc), validation=dict(passed=False))
    else:
        contexts = _host_contexts(events, model)
        source_rows = {row["source_index"]: row for row in device_events.values()}
        rule_hits = Counter()
        for index, event in enumerate(events):
            if event.get("ph") != "X" or "dur" not in event:
                continue
            device = "Physic Stream Id" in event.get("args", {})
            match = config.match(event)
            if not device and match.category is None:
                continue
            left, right = bounds(event)
            if right < left:
                continue
            rule_hits[match.matched_rule_id or "unclassified"] += 1
            source = source_rows.get(index, {})
            if device:
                owner, reason = _owner(source)
                confidence = source.get("association_confidence", "unknown")
                evidence = source.get("association_evidence", [])
                owners = source.get("cpu_step_ids", [])
            else:
                candidates = [(sid, evidence) for context, sid, evidence in contexts[(event.get("pid"), event.get("tid"))]
                              if bounds(events[context])[0] <= left < bounds(events[context])[1]
                              and right <= bounds(events[context])[1]]
                owners = sorted({sid for sid, _ in candidates if sid in steps})
                owner = owners[0] if len(owners) == 1 else None
                reason = "" if owner else "missing_or_ambiguous_host_context"
                confidence = "inferred" if owner else "conflict" if owners else "unknown"
                evidence = sorted({evidence for _, evidence in candidates})
            domain = "device" if device else "host"
            details.append(dict(source_event_id=f"{model['rank_id']}:event:{index}", source_index=index,
                                cpu_step_id=owner or "", candidate_cpu_step_ids=owners,
                                device_forward_ids=source.get("device_forward_ids", []),
                                clock_domain=domain, clock_id=_clock_id(model['rank_id'], event, domain),
                                pid=event.get("pid"), stream_or_thread=event.get("args", {}).get("Physic Stream Id", event.get("tid")),
                                name=event.get("name", ""), start_ns=left, end_ns=right, duration_us=_us(right-left),
                                category=match.category or "unclassified", matched_rule_id=match.matched_rule_id,
                                rule_source=match.rule_source, classification_exclusion_reason=match.exclusion_reason,
                                association_confidence=confidence, association_evidence=evidence,
                                included_in_unique_aggregate=owner is not None,
                                included_in_related=owner is not None and match.category in config.include_categories,
                                exclusion_reason=reason, scope="whole_event_not_cpu_or_fifo_window_clipped",
                                **canonical_semantics(steps, forwards, owners, source.get("device_forward_ids", []))))
        groups = defaultdict(list)
        for row in details:
            if row["included_in_unique_aggregate"]:
                groups[(row["cpu_step_id"], row["clock_domain"], row["clock_id"])].append(row)
        all_groups = defaultdict(list)
        step_windows = defaultdict(list)
        for (sid, domain, clock), rows in groups.items():
            all_groups[(domain, clock)].extend(rows)
            if domain == "device":
                step_windows[clock].append((min(r["start_ns"] for r in rows), max(r["end_ns"] for r in rows)))
        for (domain, clock), rows in all_groups.items():
            groups[("ALL_UNIQUE_STEPS", domain, clock)] = rows
        for sid in [*steps, "ALL_UNIQUE_STEPS"]:
            for domain in ("device", "host"):
                if not any(key[0] == sid and key[1] == domain for key in groups):
                    groups[(sid, domain, "")] = []
        for (sid, domain, clock), rows in sorted(groups.items()):
            observed = bool(rows)
            related = [r for r in rows if r["included_in_related"]]
            row = dict(cpu_step_id=sid, clock_domain=domain, clock_id=clock,
                       observation_status="observed_partial" if observed else "missing_associated_events",
                       unique_event_count=len(rows), related_event_count=len(related),
                       association_confidences=sorted({r["association_confidence"] for r in rows}),
                       cumulative_event_duration_us=_us(sum(r["end_ns"]-r["start_ns"] for r in rows)) if observed else None,
                       communication_sum_us=_us(sum(r["end_ns"]-r["start_ns"] for r in related)) if observed else None,
                       whole_event_busy_union_us=_us(union([(r["start_ns"], r["end_ns"]) for r in rows])) if observed else None,
                       device_forward_ids=sorted({f for r in rows for f in r["device_forward_ids"]}),
                       completeness="partial_observation", output_status="not_applicable_all" if sid not in steps else "associated" if steps[sid].get("output_event_id") else "missing_output_not_required_for_device_statistics")
            row.update(canonical_semantics(steps, forwards,
                                            [sid] if sid in steps else [r["cpu_step_id"] for r in rows],
                                            row["device_forward_ids"]))
            if domain == "device":
                windows = (step_windows[clock] if sid == "ALL_UNIQUE_STEPS" else [(min(r["start_ns"] for r in rows), max(r["end_ns"] for r in rows))]) if observed else []
                records = [dict(start=r["start_ns"], end=r["end_ns"], category=r["category"]) for r in rows]
                totals, _ = partition(records, windows, config)
                duration = union(windows)
                if sum(totals[state] for state in PARTITIONS) != duration:
                    raise ValueError("canonical_device_partition_mismatch")
                row.update(denominator="union_of_associated_step_device_spans" if sid == "ALL_UNIQUE_STEPS" else "associated_device_event_span",
                           denominator_us=_us(duration) if observed else None,
                           start_ns=min((a for a, _ in windows), default=None), end_ns=max((b for _, b in windows), default=None))
                for field in ("communication_union", "communication_concurrent", "nonfused_observed_union", *PARTITIONS):
                    row[field + "_us"] = _us(totals[field]) if observed else None
                for field in ("communication_union", *PARTITIONS):
                    row[field + "_pct"] = round(100 * totals[field] / duration, 6) if duration else None
                for category in CATEGORIES:
                    row[category + "_union_us"] = _us(totals[category + "_union"]) if observed else None
            else:
                row.update(denominator="not_applicable_host_cumulative_events_no_device_coverage", denominator_us=None,
                           host_related_union_us=_us(union([(r["start_ns"], r["end_ns"]) for r in related])) if observed else None,
                           host_gloo_sum_us=_us(sum(r["end_ns"]-r["start_ns"] for r in rows if r["category"] == "host_gloo")) if observed else None)
            summaries.append(row)
        included = [r for r in details if r["included_in_unique_aggregate"]]
        metadata["domain_validation"] = {}
        for domain in ("device", "host"):
            audited = [r for r in details if r["clock_domain"] == domain]
            selected = [r for r in audited if r["included_in_unique_aggregate"]]
            metadata["domain_validation"][domain] = dict(
                audited_event_count=len(audited), included_unique_event_count=len(selected),
                excluded_unique_event_count=len(audited)-len(selected),
                included_duration_sum_us=_us(sum(r["end_ns"]-r["start_ns"] for r in selected)),
                excluded_duration_sum_us=_us(sum(r["end_ns"]-r["start_ns"] for r in audited if not r["included_in_unique_aggregate"])),
                confidence_counts=dict(Counter(r["association_confidence"] for r in audited)),
                category_counts=dict(Counter(r["category"] for r in audited)),
                related_unique_event_count=sum(r["included_in_related"] for r in selected),
                configuration_excluded_unique_event_count=sum(r["category"] in CATEGORIES and not r["included_in_related"] for r in selected))
        metadata.update(rule_hit_counts=dict(rule_hits), rule_hit_scope="all_audited_whole_device_and_classified_host_events",
                        validation=dict(passed=True, step_count=len(steps), steps_with_device_statistics=len({r["cpu_step_id"] for r in included if r["clock_domain"] == "device"}),
                                        audited_event_count=len(details), included_unique_event_count=len(included),
                                        excluded_unique_event_count=len(details)-len(included),
                                        included_duration_sum_us=round(sum(r["duration_us"] for r in included), 6),
                                        excluded_duration_sum_us=round(sum(r["duration_us"] for r in details if not r["included_in_unique_aggregate"]), 6),
                                        duration_validation_scope="cumulative_event_time_not_cross_clock_coverage",
                                        excluded_reasons=dict(Counter(r["exclusion_reason"] for r in details if not r["included_in_unique_aggregate"]))))
    _csv(directory, "step_communication_summary.csv", summaries, ("cpu_step_id", "clock_domain", "observation_status"))
    _csv(directory, "step_communication_details.csv", details, ("source_event_id", "cpu_step_id", "exclusion_reason"))
    _json(directory, "step_communication_details.json", dict(metadata=metadata, summaries=summaries, events=details))
    _json(directory, "step_communication_metadata.json", metadata)
    _communication_html(directory, summaries, metadata)
    return metadata


def _page(title):
    return ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>' + title + '</title><style>body{font:14px sans-serif;margin:24px;background:#f5f7f8;color:#24313b}table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}p{line-height:1.7}.scroll{overflow:auto}small{display:block}.bar{height:8px;background:#348c85}select{margin:8px;padding:6px}td{overflow-wrap:anywhere}</style><h1>' + title + '</h1>']


def _display(value):
    return "未观测／不适用" if value is None else html.escape(str(value))


def _communication_html(directory, rows, metadata):
    parts = _page("逐 step 通信统计")
    parts.append('<p><a href="step_attribution.json">统一关联证据</a> · <a href="timeline.html">统一泳道图</a> · <a href="step_communication_details.csv">逐事件审计</a> · <a href="step_operator_report.html">逐 step 高耗时算子</a> · <a href="communication_report.html">旧 FIFO 窗口覆盖（不同口径）</a></p>')
    parts.append('<p>统计唯一归属的完整设备事件，保留它们在 CPU 调用区间之外的执行部分。每个设备进程使用独立时钟域，分区与百分比以该 step 已关联设备事件的设备侧执行耗时为分母。ALL 对各 step 的设备执行区间求并集并去重事件，跨设备覆盖另列。缺少输出时仍可查看部分设备统计，请求身份另待核验。</p><p>主机 Gloo 等通信按同进程、同线程的完整调用上下文推定归属，累计完整主机事件；主机与设备的重叠保持未测量。排除类别保留原分类。空白表示未观测或不适用，0 表示当前纳入范围内没有匹配活动。融合通信包含计算；纯网络时间、token 成本和关键路径收益还需相应证据。</p>')
    parts.append('<p>状态：' + html.escape(metadata["status"] + " " + metadata["unavailable_reason"]) + '</p><div class="scroll"><table><tr><th>CPU step／时钟域</th><th>观测与置信度</th><th>分母（微秒）</th><th>通信累计（微秒）</th><th>通信并集（微秒）</th><th>通信／分母（%）</th><th>仅通信／重叠／仅计算／其他（微秒）</th></tr>')
    for row in rows:
        ident = html.escape(row["cpu_step_id"], quote=True)
        parts.append(f'<tr id="{ident}"><td>{ident}<small>{html.escape(row["clock_id"] or row["clock_domain"])}</small></td><td>{html.escape(row["observation_status"])}<small>{html.escape(str(row["association_confidences"]))}</small></td><td>{_display(row.get("denominator_us"))}<small>{html.escape(row["denominator"])}</small></td><td>{_display(row["communication_sum_us"])}</td><td>{_display(row.get("communication_union_us", row.get("host_related_union_us")))}</td><td>{_display(row.get("communication_union_pct"))}</td><td>' + ' / '.join(_display(row.get(field + "_us")) for field in PARTITIONS) + '</td></tr>')
    parts.append('</table></div><h2>验证结果与分类配置</h2><pre>' + html.escape(json.dumps(metadata, ensure_ascii=False, indent=2)) + '</pre></html>')
    (directory / "step_communication_report.html").write_text("".join(parts), encoding="utf-8")


def _scope(event, forwards):
    roles = {forwards[fid].get("role") for fid in event["device_forward_ids"]}
    if roles == {"main_candidate"}:
        return "main"
    if roles == {"draft_mtp_candidate"}:
        return "draft"
    return "other"


def export_step_top(directory, output=None):
    """Keep legacy Top exports independent; unavailable canonical data is explicit."""
    directory = Path(directory)
    destination = Path(output) if output is not None else directory
    destination.mkdir(parents=True, exist_ok=True)
    model, rows, details, summaries, signatures = {}, [], [], [], []
    metadata = _metadata({}, "validated_unique_stage_kernel_subset_not_all_trace_workload")
    metadata.update(denominator="cumulative_included_unique_kernel_duration_per_cpu_step_and_model_scope",
                    denominator_excludes="duplicate_stage_rows; temporal_only; unknown_shared_conflict; missing_stage_signature",
                    percentage_semantics="kernel_time_share_not_wall_span_or_total_trace_workload",
                    all_step_policy="same_unique_event_set_once_per_scope_not_sum_of_overlapping_stage_rows",
                    signature_fields=["device_clock_id", *SIGNATURE_FIELDS], missing_policy="empty_scope_has_blank_denominator_not_measured_zero",
                    identity_validation="artifact_structure_and_stage_source_event_kernel_forward_step_name_stream_duration; absolute_timestamps_when_analysis_origin_available; raw_trace_not_loaded",
                    timestamp_and_duration_tolerance_ns=1)
    try:
        path = directory / "step_attribution.json"
        if not path.is_file():
            raise ValueError("missing_step_attribution_artifact_legacy_input")
        model = json.loads(path.read_text(encoding="utf-8-sig"))
        steps, device_events, forwards = validate_model(model)
        forward_members = {fid: set(forward["member_event_ids"]) for fid, forward in forwards.items()}
        metadata.update(_metadata(model, metadata["scope"]))
        operator_path = directory / "stage_operators.csv"
        if not operator_path.is_file():
            raise ValueError("missing_stage_operators_csv")
        with operator_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"kernel_id", "source_event_id", "association", "duration_us", "device_forward_id", *SIGNATURE_FIELDS} <= set(reader.fieldnames or []):
                raise ValueError("legacy_stage_schema_missing_source_identity_or_signature")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError("malformed_stage_operator_csv_row")
        origin = None
        analysis_path = directory / "analysis_metadata.json"
        if analysis_path.is_file():
            analysis = json.loads(analysis_path.read_text(encoding="utf-8-sig"))
            if not isinstance(analysis, dict):
                raise ValueError("malformed_stage_analysis_metadata")
            if analysis.get("trace_digest") and analysis["trace_digest"] != model["trace_digest"]:
                raise ValueError("stage_analysis_trace_digest_mismatch")
            if "timestamp_origin_us" in analysis:
                origin = _ns(analysis["timestamp_origin_us"])
        kernel_events, event_kernels, by_event = defaultdict(set), defaultdict(set), defaultdict(list)
        for row in rows:
            if row.get("association") == "forward_member":
                kernel_events[row.get("kernel_id", "")].add(row.get("source_event_id", ""))
                event_kernels[row.get("source_event_id", "")].add(row.get("kernel_id", ""))
            by_event[row.get("source_event_id", "")].append(row)
        accepted, diagnostic_counts = [], Counter()
        for event_id, event in device_events.items():
            owner, reason = _owner(event)
            candidates = [r for r in by_event[event_id] if r.get("association") == "forward_member"]
            if not candidates:
                reason = reason or "missing_stage_signature_forward_member_subset_only"
            errors = []
            for row in candidates:
                kernel_id = row.get("kernel_id", "")
                if not kernel_id or len(kernel_events[kernel_id]) != 1 or len(event_kernels[event_id]) != 1:
                    errors.append("conflicting_kernel_id_source_event_id")
                fid = row.get("device_forward_id")
                if fid not in event["device_forward_ids"] or fid not in forwards or event_id not in forward_members[fid]:
                    errors.append("invalid_canonical_forward_membership")
                elif forwards[fid].get("association_confidence") == "conflict":
                    errors.append("conflicting_forward_membership")
                declared_steps = sorted(filter(None, row.get("cpu_step_ids", "").split(";")))
                if declared_steps != sorted(event["cpu_step_ids"]):
                    errors.append("csv_cpu_step_ids_do_not_match_artifact")
                if row.get("name") != event["name"] or str(row.get("stream_id")) != str(event["stream"]):
                    errors.append("kernel_name_or_stream_mismatch")
                try:
                    if abs(_ns(row["duration_us"]) - (event["end_ns"]-event["start_ns"])) > 1:
                        errors.append("kernel_duration_mismatch")
                    if origin is not None and (abs(origin + _ns(row["start_us"]) - event["start_ns"]) > 1 or abs(origin + _ns(row["end_us"]) - event["end_ns"]) > 1):
                        errors.append("kernel_timestamp_mismatch")
                except (ValueError, TypeError, KeyError, InvalidOperation):
                    errors.append("invalid_kernel_duration_or_timestamp")
            if len({tuple(r.get(f, "") for f in SIGNATURE_FIELDS) for r in candidates}) > 1:
                errors.append("duplicate_kernel_signature_conflict")
            reason = ";".join(sorted(set(([reason] if reason else []) + errors)))
            scope = _scope(event, forwards)
            detail = dict(source_event_id=event_id, kernel_ids=sorted(event_kernels[event_id]),
                          cpu_step_id=owner or "", candidate_cpu_step_ids=event["cpu_step_ids"], model_scope=scope,
                          device_forward_ids=event["device_forward_ids"], association_confidence=event["association_confidence"],
                          full_duration_us=_us(event["end_ns"]-event["start_ns"]), stage_row_count=len(by_event[event_id]),
                          included_in_unique_aggregate=not reason, exclusion_reason=reason)
            semantics = canonical_semantics(steps, forwards, event["cpu_step_ids"], event["device_forward_ids"])
            detail.update(semantics, execution_phase=semantics["phase"])
            details.append(detail)
            if reason:
                diagnostic_counts.update(reason.split(";"))
            else:
                accepted.append(dict(candidates[0], cpu_step_id=owner, model_scope=scope, source_event_id=event_id,
                                     duration_ns=event["end_ns"]-event["start_ns"], association_confidence=event["association_confidence"],
                                     clock_id=f"{model['rank_id']}:device:pid:{event['pid']}",
                                     canonical_forward_ids=event["device_forward_ids"]))
        for event_id in sorted(set(by_event)-set(device_events)):
            for row in by_event[event_id]:
                details.append(dict(source_event_id=event_id, kernel_ids=[row.get("kernel_id", "")], cpu_step_id="",
                                    candidate_cpu_step_ids=[], model_scope="unknown", device_forward_ids=[],
                                    association_confidence="unknown", full_duration_us=None, stage_row_count=1,
                                    included_in_unique_aggregate=False, exclusion_reason="stage_source_event_not_in_artifact",
                                    execution_phase="unknown", **canonical_semantics({}, {})))
                diagnostic_counts["stage_source_event_not_in_artifact"] += 1
        grouped = defaultdict(list)
        for row in accepted:
            for sid in (row["cpu_step_id"], "ALL_UNIQUE_STEPS"):
                for scope in (row["model_scope"], "all"):
                    grouped[(sid, scope)].append(row)
        for sid in [*steps, "ALL_UNIQUE_STEPS"]:
            for scope in ("all", "main", "draft", "other"):
                selected = grouped[(sid, scope)]
                total = sum(r["duration_ns"] for r in selected)
                summary = dict(cpu_step_id=sid, model_scope=scope, unique_kernel_count=len(selected),
                               denominator_us=_us(total) if selected else None, denominator=metadata["denominator"],
                               observation_status="observed_stage_subset" if selected else "missing_included_stage_kernels",
                               association_confidences=sorted({r["association_confidence"] for r in selected}),
                               scope=metadata["scope"])
                semantics = canonical_semantics(steps, forwards,
                                                [sid] if sid in steps else [r["cpu_step_id"] for r in selected],
                                                [fid for r in selected for fid in r["canonical_forward_ids"]])
                summary.update(semantics, execution_phase=semantics["phase"])
                summaries.append(summary)
                by_signature = defaultdict(list)
                for row in selected:
                    by_signature[(row["clock_id"], *(row[field] for field in SIGNATURE_FIELDS))].append(row)
                signature_rows = []
                for key, occurrences in by_signature.items():
                    durations = [r["duration_ns"] for r in occurrences]
                    elapsed = sum(durations)
                    semantics = canonical_semantics(steps, forwards, [r["cpu_step_id"] for r in occurrences],
                                                    [fid for r in occurrences for fid in r["canonical_forward_ids"]])
                    signature_rows.append(dict(cpu_step_id=sid, model_scope=scope, signature_id=_digest(key)[:20],
                                               device_clock_id=key[0], **{field: occurrences[0][field] for field in SIGNATURE_FIELDS},
                                               count=len(occurrences), total_duration_us=_us(elapsed),
                                               avg_duration_us=_us(elapsed / len(occurrences)), max_duration_us=_us(max(durations)),
                                               denominator_us=_us(total), denominator=metadata["denominator"],
                                               kernel_time_share_pct=round(100 * elapsed / total, 6) if total else None,
                                               source_event_ids=sorted(r["source_event_id"] for r in occurrences),
                                               kernel_ids=sorted(r["kernel_id"] for r in occurrences),
                                               device_forward_ids=sorted({fid for r in occurrences for fid in r["canonical_forward_ids"]}),
                                               association_confidences=sorted({r["association_confidence"] for r in occurrences}),
                                               **semantics, execution_phase=semantics["phase"]))
                for rank, row in enumerate(sorted(signature_rows, key=lambda r: (-r["total_duration_us"], r["name"], r["signature_id"])), 1):
                    signatures.append(dict(rank=rank, **row))
        included_ids = {r["source_event_id"] for r in accepted}
        excluded = [r for ident, r in device_events.items() if ident not in included_ids]
        metadata["validation"] = dict(passed=True, step_count=len(steps), steps_with_included_kernels=len({r["cpu_step_id"] for r in accepted}),
                                      raw_association_event_count=len(device_events), stage_row_count=len(rows),
                                      included_unique_kernel_count=len(accepted), excluded_unique_event_count=len(excluded),
                                      included_duration_sum_us=_us(sum(r["duration_ns"] for r in accepted)),
                                      excluded_duration_sum_us=_us(sum(r["end_ns"]-r["start_ns"] for r in excluded)),
                                      duplicate_forward_member_stage_rows=sum(max(0, len([r for r in group if r.get("association") == "forward_member"])-1) for group in by_event.values()),
                                      excluded_reasons=dict(diagnostic_counts),
                                      missing_signature_event_count=sum(not any(r.get("association") == "forward_member" for r in by_event[ident]) for ident in device_events))
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        metadata.update(status="unavailable", unavailable_reason=str(exc), validation=dict(passed=False))
        details, summaries, signatures = [], [], []
    _csv(destination, "step_operator_summary.csv", summaries, ("cpu_step_id", "model_scope", "denominator_us"))
    _csv(destination, "step_operator_top20.csv", [r for r in signatures if r["rank"] <= 20], ("cpu_step_id", "model_scope", "rank"))
    _csv(destination, "step_operator_signature_summary.csv", signatures, ("cpu_step_id", "model_scope", "signature_id"))
    _csv(destination, "step_operator_details.csv", details, ("source_event_id", "exclusion_reason"))
    _json(destination, "step_operator_metadata.json", metadata)
    _operator_html(destination, signatures, summaries, metadata)
    return metadata


def _operator_html(directory, signatures, summaries, metadata):
    parts = _page("逐 CPU step 高耗时算子（完整唯一 kernel 时间）")
    parts.append('<p><a href="step_attribution.json">统一关联证据与 canonical ID</a> · <a href="timeline.html">统一泳道图</a> · <a href="step_operator_signature_summary.csv">全部签名 CSV</a> · <a href="step_operator_details.csv">逐事件纳入／排除审计</a> · <a href="step_communication_report.html">逐 step 通信</a></p><p>排名与占比分母是所选 step／main、draft、other 范围内纳入的唯一算子累计执行时间，不是墙钟、设备侧执行耗时、全部 trace 负载或 token 成本。跨阶段重复行只计一次；形状、类型、格式、流与设备时钟分别保留签名。CSV 的 step、forward、源事件及 kernel 身份需与统一关联核对。未归属、共享、冲突及缺少阶段签名的原始设备事件保留审计，不进入分母。phase 与角色确认来自各 canonical step／forward 的证据；无证据时仍为 unknown／候选。源码角色确认不等于设备成员归属或完整性验证，推定归属及部分观测限制不变。</p>')
    if metadata.get("phase_counts", {}).get("decode_path"):
        parts.append('<p>源码+执行分支确认decode执行路径，不证明请求token阶段/warmup。</p>')
    parts.append('<p>状态：' + html.escape(metadata["status"] + " " + metadata["unavailable_reason"]) + '</p><label>CPU step <select id="step">')
    step_ids = sorted({row["cpu_step_id"] for row in summaries})
    for sid in step_ids:
        parts.append('<option value="' + html.escape(sid, quote=True) + '">' + html.escape(sid) + '</option>')
    parts.append('</select></label><label>模型范围 <select id="scope"><option value="all">全部模型角色范围</option><option value="main">main（确认状态见逐项证据）</option><option value="draft">DSpark／draft（确认状态见逐项证据）</option><option value="other">其他</option></select></label>')
    by_group = defaultdict(list)
    for row in signatures:
        if row["rank"] <= 20:
            by_group[(row["cpu_step_id"], row["model_scope"])].append(row)
    for summary in summaries:
        sid, scope = summary["cpu_step_id"], summary["model_scope"]
        phase_note = ('执行路径 phase：' + html.escape(summary["execution_phase"]) + '；源码角色确认：'
                      + ('全部所选 forward 已确认' if summary["role_verified"] else '未全部确认／无所选 forward')
                      + '；请求 token 阶段：' + html.escape(summary["request_phase"]) + '。')
        parts.append(f'<section data-step="{html.escape(sid, quote=True)}" data-scope="{scope}"><h2>{html.escape(sid)} / {scope}</h2><p>{phase_note}</p><p>纳入唯一 kernel：{summary["unique_kernel_count"]}；累计 kernel 时间分母：{_display(summary["denominator_us"])} 微秒。<a href="step_communication_report.html#{html.escape(sid, quote=True)}">同 canonical step 通信</a></p><div class="scroll"><table><tr><th>排名／算子</th><th>签名（流／输入输出形状／类型／格式）</th><th>次数</th><th>完整累计（微秒）</th><th>累计 kernel 时间占比（%）</th><th>canonical forward／源事件</th></tr>')
        for row in by_group[(sid, scope)]:
            share = row["kernel_time_share_pct"] or 0
            signature = {field: row[field] for field in SIGNATURE_FIELDS if field != "name"}
            parts.append(f'<tr><td>{row["rank"]}. {html.escape(row["name"])}</td><td>{html.escape(json.dumps(signature, ensure_ascii=False))}</td><td>{row["count"]}</td><td>{row["total_duration_us"]}</td><td>{_display(row["kernel_time_share_pct"])}<div class="bar" style="width:{share}%"></div></td><td>' + html.escape("; ".join(row["device_forward_ids"] + row["source_event_ids"])) + '</td></tr>')
        parts.append('</table></div></section>')
    parts.append('<script>const step=document.getElementById("step"),scope=document.getElementById("scope");function filter(){document.querySelectorAll("section[data-step]").forEach(e=>e.hidden=e.dataset.step!==step.value||e.dataset.scope!==scope.value)}step.addEventListener("change",filter);scope.addEventListener("change",filter);filter();</script><h2>验证摘要与分母说明</h2><pre>' + html.escape(json.dumps(metadata, ensure_ascii=False, indent=2)) + '</pre></html>')
    (directory / "step_operator_report.html").write_text("".join(parts), encoding="utf-8")
