"""Evidence-preserving workload views over canonical steps and the full kernel CSV."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .attribution import bounds, union
from .communication import partition
from .step_statistics import UNIQUE_QUALITIES, canonical_semantics
from .variants import aggregate as aggregate_variants


ROLES = {"main_candidate": "main", "draft_mtp_candidate": "draft"}
COUNTERS = ("aic_mac_time(us)", "aiv_vec_time(us)", "aic_mte2_time(us)",
            "aic_mte3_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)")
RESOURCE_RATIOS = {
    "cube": ("aic_mac_ratio",),
    "vector": ("aiv_vec_ratio",),
    "hbm": ("aic_mte2_ratio", "aic_mte3_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio"),
}
SIGNATURES = {"input_shapes": "Input Shapes", "input_dtypes": "Input Data Types",
              "input_formats": "Input Formats", "output_shapes": "Output Shapes",
              "output_dtypes": "Output Data Types", "output_formats": "Output Formats",
              "stream_id": "Stream ID"}
ESTIMATES = {"flops": "FLOP", "normalized_compute_ns": "ns",
             "logical_read_bytes": "byte", "logical_write_bytes": "byte"}


def _jsonable(value, *, exact_decimals=False):
    if isinstance(value, Decimal):
        if exact_decimals:
            return str(value)
        return int(value) if value.is_finite() and value == value.to_integral_value() else float(value) if value.is_finite() else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v, exact_decimals=exact_decimals) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_jsonable(v, exact_decimals=exact_decimals) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _number(value):
    try:
        number = Decimal(str(value).strip())
        if not number.is_finite() or number < 0:
            return None
        return int(number) if number == number.to_integral_value() else float(number)
    except (InvalidOperation, ValueError, TypeError):
        return None


def _ns(value):
    number = Decimal(str(value).strip())
    if not number.is_finite():
        raise ValueError("nonfinite_timestamp_or_duration")
    return int(number * 1000)


def _identity(value):
    text = str(value).strip() if value is not None else ""
    if text.lower() in ("", "n/a", "nan", "none", "null", "-1", "4294967295"):
        return None
    try:
        number = Decimal(text)
        return str(int(number)) if number.is_finite() and number == number.to_integral_value() else text
    except InvalidOperation:
        return text


def _field(row, names):
    return next((row[name] for name in names if name in row), None)


class _EvidenceCatalog:
    def __init__(self):
        self.evidence_sets = {}
        self.estimator_sources = {}

    def intern(self, items):
        values = list(items)
        if not values:
            return []
        encoded = json.dumps(values, ensure_ascii=True, separators=(",", ":"), default=str)
        key = "evidence:" + hashlib.sha256(encoded.encode()).hexdigest()[:24]
        self.evidence_sets.setdefault(key, values)
        return [key]

    def estimator_evidence(self, items):
        result = []
        for item in items:
            if isinstance(item, dict):
                encoded = json.dumps(item, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
                key = "estimator-source:" + hashlib.sha256(encoded.encode()).hexdigest()[:24]
                self.estimator_sources.setdefault(key, deepcopy(item))
                result.append(key)
            else:
                result.append(str(item))
        return result


def _metric(value, unit, formula, *, denominator_ns=None, coverage=None, evidence=(),
            source_type="measured", status=None, denominator=None, catalog=None):
    return dict(value=value, unit=unit, source_type=source_type,
                status=status or ("available" if value is not None else "unavailable"),
                formula=formula, denominator=denominator or dict(
                    kind="sum_per_step_scope_spans", value=denominator_ns, unit="ns"),
                denominator_ns=denominator_ns, coverage=deepcopy(coverage or {}),
                evidence=catalog.intern(evidence) if catalog is not None else list(evidence))


def _clock(source):
    pid = source.get("pid")
    if pid is None or str(pid).strip() == "":
        return None
    device = _field(source.get("args", {}), ("Device Id", "Device ID", "device_id"))
    return json.dumps([pid, device], ensure_ascii=True, separators=(",", ":"))


def _membership(row, forwards):
    owners = row["cpu_step_ids"]
    if len(owners) != 1 or row["association_confidence"] not in UNIQUE_QUALITIES:
        return None, None, "shared_conflicting_or_unknown_step_owner"
    ids = row["device_forward_ids"]
    if len(ids) > 1:
        return None, None, "multiple_forward_memberships"
    if not ids:
        return owners[0], None, "no_canonical_model_forward"
    forward = forwards[ids[0]]
    if (forward.get("association_confidence") == "conflict"
            or forward.get("step_association_confidence") == "conflict"
            or len(forward.get("cpu_step_ids", [])) > 1
            or (forward.get("cpu_step_ids") and forward["cpu_step_ids"] != owners)):
        return None, None, "conflicting_forward_membership"
    scope = ROLES.get(forward.get("role"))
    return owners[0], scope, "" if scope else "canonical_role_not_model_main_or_draft"


def _category(source, config):
    match = config.match(source)
    name = source.get("name", "")
    task = str(source.get("args", {}).get("Task Type", ""))
    copy_api = re.search(r"(?:^|[ _/:])(?:aclnn)?(?:inplacecopy|copy)(?:_|$)", name, re.I)
    if match.category == "device_copy_unknown" or copy_api or re.search(r"memcpy|memset", name + " " + task, re.I):
        auxiliary = "copy"
    elif re.search(r"(?:stream|event)?wait|waittask", name + " " + task, re.I):
        auxiliary = "wait"
    elif re.search(r"event(?:record|reset)|recordevent|notify|(?:^|[ _])event(?:$|[ _])", name + " " + task, re.I):
        auxiliary = "event_management"
    elif match.category == "compute" or (match.category in ("device_collective", "fused_communication") and not match.exclusion_reason):
        auxiliary = None
    else:
        auxiliary = "excluded_" + match.category if match.category and match.exclusion_reason else "unknown"
    return dict(category=match.category, matched_rule_id=match.matched_rule_id,
                rule_source=match.rule_source, exclusion_reason=match.exclusion_reason,
                auxiliary_category=auxiliary, operator=auxiliary is None)


def _event_rows(events, device_events, forwards, config):
    result = []
    for row in device_events.values():
        source = events[row["source_index"]]
        owner, scope, reason = _membership(row, forwards)
        forward_rows = [forwards[fid] for fid in row["device_forward_ids"]]
        result.append(dict(source_event_id=row["event_id"], source_index=row["source_index"],
                           name=row["name"], start_ns=row["start_ns"], end_ns=row["end_ns"],
                           duration_ns=row["end_ns"] - row["start_ns"], pid=row["pid"],
                           stream_id=str(row["stream"]), clock_id=_clock(source),
                           step_ids=list(row["cpu_step_ids"]), owner=owner, scope=scope,
                           device_forward_ids=list(row["device_forward_ids"]),
                           association_confidence=row["association_confidence"],
                           membership_reason=reason, role_verified=bool(forward_rows) and all(f.get("role_verified") is True for f in forward_rows),
                           role_evidence=[f.get("role_evidence", f.get("evidence", "unknown")) for f in forward_rows],
                           completeness=[f.get("completeness", "unknown") for f in forward_rows],
                           raw=_jsonable(source, exact_decimals=True), **_category(source, config)))
    return result


def _match_kernels(path, rows, estimator, catalog):
    index = defaultdict(list)
    for event in rows:
        index[(_identity(event["stream_id"]), event["name"], event["start_ns"])].append(event)
    audits = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Name", "Stream ID", "Start Time(us)", "Duration(us)"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("kernel_details_missing_columns:" + ",".join(sorted(required - set(reader.fieldnames or []))))
        for ordinal, raw in enumerate(reader):
            record = dict(kernel_id=f"kernel:{ordinal}", csv_line=ordinal + 2, name=raw.get("Name", ""),
                          raw=dict(raw), perf=dict(raw_ref=f"kernel:{ordinal}", fields_ref="audit.native_counter_fields"),
                          estimates=None, source_event_id=None, step_ids=[], scope=None, status="unmatched",
                          reasons=[], candidate_event_ids=[])
            audits.append(record)
            try:
                start, duration = _ns(raw["Start Time(us)"]), _ns(raw["Duration(us)"])
                if Decimal(raw["Duration(us)"]) < 0:
                    raise ValueError("negative_duration")
            except (InvalidOperation, TypeError, ValueError) as exc:
                record["reasons"] = ["invalid_kernel_timestamp_or_duration:" + str(exc)]
                continue
            record.update(start_ns=start, duration_ns=duration)
            candidates = [event for delta in (-1, 0, 1)
                          for event in index[(_identity(raw["Stream ID"]), raw["Name"], start + delta)]]
            record["candidate_event_ids"] = [event["source_event_id"] for event in candidates]
            matches = []
            mismatches = set()
            for event in candidates:
                if abs(event["duration_ns"] - duration) > 1:
                    mismatches.add("duration_mismatch")
                    continue
                args = event["raw"].get("args", {})
                valid = True
                for label, csv_names, trace_names in (
                    ("task_id", ("Task ID", "Task Id"), ("Task Id", "Task ID")),
                    ("model_id", ("Model ID", "Model Id"), ("Model Id", "Model ID"))):
                    csv_id, trace_id = _identity(_field(raw, csv_names)), _identity(_field(args, trace_names))
                    if csv_id is not None and trace_id is not None and csv_id != trace_id:
                        mismatches.add(label + "_mismatch")
                        valid = False
                if valid:
                    matches.append(event)
            if len(matches) != 1:
                record["status"] = "ambiguous" if matches else "unmatched"
                record["reasons"] = ["multiple_matching_device_events"] if matches else sorted(mismatches) or ["no_stream_name_start_match"]
                continue
            event = matches[0]
            record.update(source_event_id=event["source_event_id"], step_ids=event["step_ids"], scope=event["scope"],
                          device_forward_ids=event["device_forward_ids"], status="matched", owner=event["owner"],
                          category=event["category"], auxiliary_category=event["auxiliary_category"],
                          clock_id=event["clock_id"], role_verified=event["role_verified"], role_evidence=event["role_evidence"])
            record["reasons"] = [event["membership_reason"]] if event["membership_reason"] else []
    counts = Counter(row["source_event_id"] for row in audits if row["status"] == "matched")
    for row in audits:
        if row["status"] == "matched" and counts[row["source_event_id"]] > 1:
            row.update(status="duplicate", reasons=row["reasons"] + ["multiple_csv_rows_for_device_event"])
        elif row["status"] == "matched":
            # A private copy prevents an estimator from altering the retained CSV evidence.
            estimate = estimator(deepcopy(row["raw"]))
            if not isinstance(estimate, dict):
                raise ValueError("kernel_estimator_must_return_dictionary")
            row["estimates"] = deepcopy(estimate)
            row["estimates"]["evidence"] = catalog.estimator_evidence(estimate.get("evidence", []))
    return audits


def _span(rows):
    clocks = {row["clock_id"] for row in rows}
    if not rows:
        reason = "empty_scope"
    elif None in clocks:
        reason = "missing_device_pid"
    elif len(clocks) != 1:
        reason = "multiple_device_clocks"
    else:
        start, end = min(r["start_ns"] for r in rows), max(r["end_ns"] for r in rows)
        busy = union((r["start_ns"], r["end_ns"]) for r in rows)
        return dict(status="available", reason="", start_ns=start, end_ns=end, span_ns=end-start,
                    busy_ns=busy, gap_ns=end-start-busy, clock_id=next(iter(clocks)))
    return dict(status="unavailable", reason=reason, start_ns=None, end_ns=None,
                span_ns=None, busy_ns=None, gap_ns=None, clock_id=None)


def _host_duration(step, events, rank):
    ident = step.get("output_event_id")
    prefix = rank + ":event:"
    if not isinstance(ident, str) or not ident.startswith(prefix):
        return None, "no_canonical_output_link"
    try:
        index = int(ident[len(prefix):])
        output = events[index] if 0 <= index < len(events) else {}
        left, end = bounds(output)
    except (ValueError, KeyError, TypeError):
        return None, "invalid_canonical_output_event"
    association = str(step.get("output_association", "unknown"))
    if (output.get("pid") != step.get("pid") or "Physic Stream Id" in output.get("args", {})
            or end != step.get("output_end_ns") or left < step["execute_start_ns"]
            or association.startswith("unknown") or "conflict" in association):
        return None, "output_link_or_same_host_clock_unverified"
    return end - step["execute_start_ns"], "same_host_pid_canonical_output_link"


def _coverage(records, expected, field=None):
    known = [row for row in records if field is None or _number((row.get("estimates") or {}).get(field)) is not None]
    total_duration = sum(row["duration_ns"] for row in expected)
    covered_ids = {row["source_event_id"] for row in known}
    covered_duration = sum(row["duration_ns"] for row in expected if row["source_event_id"] in covered_ids)
    return dict(covered_count=len(known), total_count=len(expected), missing_count=len(expected)-len(known),
                covered_kernel_duration_ns=covered_duration, total_kernel_duration_ns=total_duration,
                kernel_duration_coverage_pct=100*covered_duration/total_duration if total_duration else None,
                kind="kernel_count_and_kernel_duration_not_flops_coverage")


def _counter_summary(records, catalog):
    result = {}
    for field in COUNTERS:
        values = [_number(row["raw"].get(field)) for row in records]
        valid = [value for value in values if value is not None]
        result[field] = dict(valid_count=len(valid), missing_count=len(values)-len(valid),
                             sum=sum(valid) if valid else None, aggregation_semantics="unverified",
                             raw_values_ref="kernels[].raw[" + field + "]", 
                             metric=_metric(sum(valid) if valid else None, "us", "Σ CSV 原始计数器值；聚合语义未经验证，不能解释为整芯片利用率",
                                            status="measured_aggregation_unverified" if valid else "unavailable",
                                            coverage=dict(valid_count=len(valid), missing_count=len(values)-len(valid)),
                                            evidence=[row["kernel_id"] for row in records], catalog=catalog))
    return result


def _ratio_summary(records, expected, catalog, kernel_duration_ns):
    result = {}
    for name, fields in RESOURCE_RATIOS.items():
        samples = []
        for row in records:
            values = [_number(row["raw"].get(field)) for field in fields]
            valid = [value for value in values if value is not None and value <= 1]
            if valid and row["duration_ns"] > 0:
                samples.append((row, max(valid)))
        duration = sum(row["duration_ns"] for row, _ in samples)
        formula = "Σ (CSV ratio × kernel 耗时) / Σ 有效 ratio 的 kernel 耗时 × 100"
        if name == "hbm":
            formula += "；每次调用先取四个 MTE ratio 中有效值的最大值"
        metric = _metric(
            100 * sum(row["duration_ns"] * ratio for row, ratio in samples) / duration if duration else None,
            "%", formula, denominator_ns=duration or None,
            denominator=dict(kind="valid_ratio_kernel_duration", value=duration, unit="ns"),
            coverage=_coverage([row for row, _ in samples], expected),
            evidence=[row["kernel_id"] for row, _ in samples], catalog=catalog,
            source_type="csv_ratio" if name != "hbm" else "csv_mte_ratio_max")
        metric["fields"] = list(fields)
        result[name] = metric
    communication = [row for row in records if row.get("category") in ("device_collective", "fused_communication")]
    communication_expected = [row for row in expected if row.get("category") in ("device_collective", "fused_communication")]
    result["communication"] = _metric(
        100 * sum(row["duration_ns"] for row in communication) / kernel_duration_ns
        if communication and kernel_duration_ns else None,
        "%", "该通信算子累计 kernel 耗时 / 当前轮次及模型范围内全部已匹配算子累计 kernel 耗时 × 100；融合通信计入整个 kernel 耗时，非通信链路利用率",
        denominator_ns=kernel_duration_ns,
        denominator=dict(kind="selected_operator_kernel_duration", value=kernel_duration_ns, unit="ns"),
        coverage=_coverage(communication, communication_expected),
        evidence=[row["kernel_id"] for row in communication], catalog=catalog,
        source_type="kernel_duration_share",
        status="not_applicable" if not communication_expected else None)
    result["communication"]["fields"] = ["Duration(us)"]
    return result


def refresh_resource_ratios(report):
    """Rebuild heatmap ratios from saved matched CSV records, without rereading trace."""
    catalog = _EvidenceCatalog()
    catalog.evidence_sets = report["audit"]["evidence_sets"]
    kernels = {row["source_event_id"]: row for row in report["kernels"] if row["status"] == "matched"}
    expected = {row["source_event_id"]: row for row in report["audit"]["device_events"]}
    for view in report["views"]:
        by_name = defaultdict(list)
        kernel_duration_ns = sum(operator["duration_ns"] for operator in view["operators"])
        scopes = ("main", "draft") if view["scope"] == "model" else (view["scope"],)
        for row in expected.values():
            if row["owner"] in view["step_ids"] and row["scope"] in scopes and row["operator"]:
                by_name[row["name"]].append(row)
        for operator in view["operators"]:
            for group in [operator, *operator["signatures"]]:
                ids = group["source_event_ids"]
                group["resource_ratios"] = _ratio_summary([kernels[key] for key in ids],
                    by_name[operator["name"]] if group is operator else [expected[key] for key in ids], catalog, kernel_duration_ns)
    for call in report.get('drilldown', {}).get('calls', []):
        kernel_duration_ns = sum(op['duration_ns'] for op in call['operators'])
        for operator in call['operators']:
            for group in [operator, *operator['signatures']]:
                ids = group['source_event_ids']
                group['resource_ratios'] = _ratio_summary([kernels[key] for key in ids],
                    [expected[key] for key in ids], catalog, kernel_duration_ns)
    return report


def _estimate_summary(records, expected, denominator_ns, hardware, catalog):
    result = {}
    evidence = [row["source_event_id"] for row in records]
    for field, unit in ESTIMATES.items():
        values = [_number((row.get("estimates") or {}).get(field)) for row in records]
        known = [value for value in values if value is not None]
        result[field] = _metric(sum(known) if known else None, unit, "Σ 已支持唯一 kernel 的 " + field + "；未知值不补零",
                                denominator_ns=denominator_ns, coverage=_coverage(records, expected, field),
                                evidence=evidence, source_type="estimated_supported_subset", catalog=catalog,
                                status="estimated_supported_subset" if known else "unavailable")
    result["coverage"] = _coverage(records, expected, "flops")
    reasons = Counter()
    for row in records:
        estimate = row.get("estimates") or {}
        if any(_number(estimate.get(field)) is None for field in ESTIMATES):
            reasons.update(estimate.get("reasons") or [estimate.get("status", "estimate_fields_unknown")])
    if len(records) < len(expected):
        reasons["missing_or_rejected_kernel_csv_record"] += len(expected)-len(records)
    result["unknown_reasons"] = dict(reasons)
    result["formula_ids"] = sorted({str((r.get("estimates") or {}).get("formula_id", "unknown")) for r in records})
    result["evidence"] = catalog.intern(sorted({str(item) for r in records for item in (r.get("estimates") or {}).get("evidence", [])}))
    normalized = result["normalized_compute_ns"]["value"]
    result["compute_estimate_pct"] = _metric(100*normalized/denominator_ns if normalized is not None and denominator_ns else None,
        "%", "Σ 单 kernel FLOPs/对应 dtype 规格峰值 / Σ 所选逐 step 设备侧执行耗时 × 100；不是 MFU",
        denominator_ns=denominator_ns, coverage=result["normalized_compute_ns"]["coverage"], evidence=evidence, catalog=catalog,
        source_type="estimated_supported_subset", status="estimated_supported_subset" if normalized is not None and denominator_ns else "unavailable")
    pair_records = [r for r in records if all(_number((r.get("estimates") or {}).get(k)) is not None for k in ("logical_read_bytes", "logical_write_bytes"))]
    pair_bytes = sum(_number(r["estimates"]["logical_read_bytes"])+_number(r["estimates"]["logical_write_bytes"]) for r in pair_records) if pair_records else None
    bandwidth = pair_bytes/(denominator_ns*1e-9) if pair_bytes is not None and denominator_ns else None
    pair_coverage = _coverage(pair_records, expected)
    result["logical_bandwidth_bytes_s"] = _metric(bandwidth, "byte/s", "Σ 同时具有读/写估计的 kernel 逻辑字节 / (Σ 逐 step 设备侧执行耗时 × 1e-9)；非实测 HBM 流量",
        denominator_ns=denominator_ns, coverage=pair_coverage, evidence=evidence, source_type="estimated_supported_subset", catalog=catalog,
        status="estimated_supported_subset" if bandwidth is not None else "unavailable")
    spec = _number(hardware.get("hbm_bandwidth_bytes_s"))
    result["logical_bandwidth_pct"] = _metric(100*bandwidth/spec if bandwidth is not None and spec else None, "%",
        "逻辑字节速率 / 所配置 HBM 规格带宽 × 100；不是实测 HBM 利用率",
        denominator_ns=denominator_ns, coverage=pair_coverage, evidence=evidence, source_type="estimated_supported_subset", catalog=catalog,
        status="estimated_supported_subset" if bandwidth is not None and spec else "unavailable",
        denominator=dict(kind="hardware_hbm_bandwidth", value=spec, unit="byte/s", time_denominator_ns=denominator_ns))
    return result


def _operators(records, expected, denominator_ns, hardware, catalog):
    kernel_sum = sum(row["duration_ns"] for row in records)
    expected_by_id = {row["source_event_id"]: row for row in expected}
    expected_by_name = defaultdict(list)
    for row in expected:
        expected_by_name[row["name"]].append(row)
    groups = defaultdict(list)
    for row in records:
        groups[row["name"]].append(row)
    result = []
    for name, members in groups.items():
        signatures = defaultdict(list)
        for row in members:
            signature = tuple(str(row["raw"].get(csv_key, "")) for csv_key in SIGNATURES.values())
            signatures[signature].append(row)
        rendered = []
        for signature, kernels in signatures.items():
            duration = sum(row["duration_ns"] for row in kernels)
            digest = hashlib.sha256(json.dumps([name, signature], ensure_ascii=True).encode()).hexdigest()[:20]
            ids = {row["source_event_id"] for row in kernels}
            rendered.append(dict(signature_id="signature:"+digest, **dict(zip(SIGNATURES, signature)),
                count=len(kernels), duration_ns=duration, kernel_share_pct=100*duration/kernel_sum if kernel_sum else None,
                span_ratio_pct=100*duration/denominator_ns if denominator_ns else None,
                source_event_ids=sorted(ids), kernel_ids=[row["kernel_id"] for row in kernels],
                estimates=_estimate_summary(kernels, [expected_by_id[row["source_event_id"]] for row in kernels], denominator_ns, hardware, catalog),
                counters=_counter_summary(kernels, catalog),
                resource_ratios=_ratio_summary(kernels, [expected_by_id[row["source_event_id"]] for row in kernels], catalog, kernel_sum)))
        ids = {row["source_event_id"] for row in members}
        duration = sum(row["duration_ns"] for row in members)
        result.append(dict(name=name, count=len(members), duration_ns=duration,
            kernel_share_pct=100*duration/kernel_sum if kernel_sum else None,
            span_ratio_pct=100*duration/denominator_ns if denominator_ns else None,
            source_event_ids=sorted(ids), signatures=sorted(rendered, key=lambda r: (-r["duration_ns"], r["signature_id"])),
            estimates=_estimate_summary(members, expected_by_name[name], denominator_ns, hardware, catalog),
            counters=_counter_summary(members, catalog),
            resource_ratios=_ratio_summary(members, expected_by_name[name], catalog, kernel_sum)))
    result.sort(key=lambda row: (-row["duration_ns"], row["name"]))
    cumulative = 0
    for row in result:
        cumulative += row["duration_ns"]
        row["cumulative_share_pct"] = 100*cumulative/kernel_sum if kernel_sum else None
    return result


def _communication(rows, step_ids, scope, config, catalog):
    per_step, partitions = [], []
    for sid in step_ids:
        selected = [row for row in rows if row["owner"] == sid]
        span = _span(selected)
        groups = defaultdict(list)
        for row in selected:
            groups[row["clock_id"]].append(row)
        for clock, group in groups.items():
            clock_span = _span(group)
            values = None
            if clock_span["span_ns"] is not None:
                records = [dict(start=r["start_ns"], end=r["end_ns"], category=r["category"]) for r in group]
                totals, _ = partition(records, [(clock_span["start_ns"], clock_span["end_ns"])], config)
                values = {"communication_union_ns": totals["communication_union"], "communication_overlap_ns": totals["overlap"],
                          "compute_union_ns": totals["compute_only"]+totals["overlap"],
                          "communication_only_ns": totals["communication_only"], "compute_only_ns": totals["compute_only"], "other_ns": totals["other"]}
            partitions.append(dict(step_id=sid, clock_id=clock, denominator_ns=clock_span["span_ns"], status=clock_span["status"],
                                   source_event_ids=[r["source_event_id"] for r in group], values=values))
        own = [p for p in partitions if p["step_id"] == sid]
        per_step.append(dict(step_id=sid, status=span["status"], reason=span["reason"], denominator_ns=span["span_ns"],
                             values=own[0]["values"] if span["status"] == "available" else None))
    valid = [row for row in per_step if row["values"] is not None]
    denominator = sum(row["denominator_ns"] for row in valid) if valid else None
    coverage = dict(selected_step_count=len(step_ids), observed_step_count=len(valid),
                    excluded_step_ids=[r["step_id"] for r in per_step if r["values"] is None])
    evidence = [row["source_event_id"] for row in rows]
    metrics = {}
    for key in ("communication_union_ns", "communication_overlap_ns", "compute_union_ns", "communication_only_ns", "compute_only_ns", "other_ns"):
        value = sum(row["values"][key] for row in valid) if valid else None
        metrics[key] = _metric(value, "ns", "Σ 每 step 同一设备时钟内区间并集/交集；不跨 step 合并窗口", denominator_ns=denominator,
                               coverage=coverage, evidence=evidence, status="partial" if valid and len(valid) != len(step_ids) else None, catalog=catalog)
    comm = metrics["communication_union_ns"]["value"]
    metrics["communication_pct"] = _metric(100*comm/denominator if comm is not None and denominator else None, "%",
        "Σ 每 step 通信并集 / Σ 每 step 所选设备侧执行耗时 × 100", denominator_ns=denominator, coverage=coverage, evidence=evidence, catalog=catalog)
    return dict(scope=scope, scope_label="所选模型范围" if scope != "whole_step_device" else "整 step 唯一归属设备范围（含图外事件）",
                status="available" if valid and len(valid) == len(step_ids) else "partial" if valid else "unavailable",
                denominator_ns=denominator, denominator_label="逐 step 同一设备范围的设备侧执行耗时之和（非 trace 墙钟）",
                metrics=metrics, per_step=per_step, device_partitions=partitions, coverage=coverage)


def _auxiliary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["auxiliary_category"]:
            groups[(row["name"], row["auxiliary_category"])].append(row)
    return [dict(name=name, category=category, count=len(group), duration_ns=sum(r["duration_ns"] for r in group),
                 source_event_ids=[r["source_event_id"] for r in group])
            for (name, category), group in sorted(groups.items())]


def _view(selection, scope, step_ids, step_rows, rows, kernels, hardware, config, catalog, *, kernel_index=None, device_communication=None):
    step_id_set = set(step_ids)
    selected = [row for row in rows if row["owner"] in step_id_set and row["scope"] in (("main", "draft") if scope == "model" else (scope,))]
    selected_by_step = defaultdict(list)
    for row in selected:
        selected_by_step[row['owner']].append(row)
    spans = [(sid, _span(selected_by_step[sid])) for sid in step_ids]
    valid = [(sid, span) for sid, span in spans if span["span_ns"] is not None]
    valid_ids = {sid for sid, _ in valid}
    denominator = sum(span["span_ns"] for _, span in valid) if valid else None
    evidence = [row["source_event_id"] for row in selected]
    expected = [row for row in selected if row["operator"]]
    operator_ids = {row["source_event_id"] for row in expected}
    if kernel_index is None:
        records = [row for row in kernels if row["status"] == "matched" and row["source_event_id"] in operator_ids]
    else:
        records = [pair for eid in operator_ids for pair in kernel_index.get(eid, ())]
        records = [row for _, row in sorted(records, key=lambda pair: pair[0])]
    coverage = dict(selected_step_count=len(step_ids), observed_step_count=len(valid),
                    excluded_step_ids=[sid for sid, span in spans if span["span_ns"] is None],
                    excluded_step_reasons={sid: span["reason"] for sid, span in spans if span["span_ns"] is None},
                    source_event_count=len(selected), **_coverage(records, expected),
                    completeness="partial_observation_not_certified", role_verified=bool(selected) and all(r["role_verified"] for r in selected),
                    role_evidence=sorted({str(v) for r in selected for v in r["role_evidence"]}))
    partial = len(valid) != len(step_ids) or len(records) != len(expected)
    status = "partial" if valid and partial else "available" if valid else "unavailable"
    metric_status = "partial" if valid and partial else None
    metrics = dict(duration_ns=_metric(denominator/len(valid) if valid else None, "ns",
        "Σ 已观测逐 step 所选模型设备侧执行耗时 / 已观测 step 数",
        denominator_ns=denominator, coverage=coverage, evidence=evidence, status=metric_status, catalog=catalog,
        denominator=dict(kind="observed_step_count", value=len(valid), unit="step", sum_span_ns=denominator,
                         description="均值的分母为已观测 step 数；占比的分母为这些 step 设备侧执行耗时之和")),
        busy_ns=_metric(sum(span["busy_ns"] for _, span in valid)/len(valid) if valid else None, "ns",
            "Σ 每 step 模型设备活动时间（成员事件区间并集的总时长） / 已观测 step 数", denominator_ns=denominator, coverage=coverage, evidence=evidence, status=metric_status, catalog=catalog),
        gap_ns=_metric(sum(span["gap_ns"] for _, span in valid)/len(valid) if valid else None, "ns",
            "Σ (模型设备侧执行耗时 − 成员设备活动时间) / 已观测 step 数；缺口不是已证明空闲", denominator_ns=denominator, coverage=coverage, evidence=evidence, status=metric_status, catalog=catalog))
    host = [step_rows[sid]["host_duration_ns"] for sid in step_ids if step_rows[sid]["host_duration_ns"] is not None]
    metrics["host_duration_ns"] = _metric(sum(host)/len(host) if host and valid else None, "ns", "同 host pid 的 execute→canonical output 辅助耗时均值；不混入模型设备侧执行耗时",
        denominator=dict(kind="observed_host_step_count", value=len(host), unit="step"), coverage=dict(observed_step_count=len(host), selected_step_count=len(step_ids)),
        evidence=[step_rows[sid]["host_output_event_id"] for sid in step_ids if step_rows[sid]["host_output_event_id"]], catalog=catalog)
    # Keep all known resource amounts, but never divide them by a partial clock denominator.
    resources_denominator = denominator if all(row["owner"] in valid_ids for row in expected) else None
    estimates = _estimate_summary(records, expected, resources_denominator, hardware, catalog)
    for key in ("compute_estimate_pct", "logical_read_bytes", "logical_write_bytes", "logical_bandwidth_bytes_s", "logical_bandwidth_pct"):
        metrics[key] = estimates[key]
    comm = _communication(selected, step_ids, scope, config, catalog)
    device = (device_communication if device_communication is not None else
              _communication([r for r in rows if r["owner"] in step_id_set], step_ids, "whole_step_device", config, catalog))
    for key in ("communication_union_ns", "communication_overlap_ns", "communication_pct"):
        metrics[key] = comm["metrics"][key]
    for key, unit in (("mfu_pct", "%"), ("network_bandwidth_bytes_s", "byte/s"), ("actual_hbm_bandwidth_bytes_s", "byte/s"), ("token_throughput", "token/s")):
        metrics[key] = _metric(None, unit, "未采集足够证据，不可由逻辑估计或候选 token 参数替代", source_type="unavailable", evidence=[])
    operators = _operators(records, expected, denominator if len(valid) == len(step_ids) else None, hardware, catalog)
    hotspots = aggregate_variants(records)
    hotspot_total = sum(row['duration_ns'] for row in hotspots)
    cumulative = 0
    for row in hotspots:
        cumulative += row['duration_ns']
        row['kernel_share_pct'] = 100*row['duration_ns']/hotspot_total if hotspot_total else None
        row['cumulative_share_pct'] = 100*cumulative/hotspot_total if hotspot_total else None
    conclusions = []
    if valid:
        conclusions.append(dict(text=f"所选范围内，{len(valid)} 个 step 有设备侧执行耗时数据：合计 {denominator} ns，平均每 step {denominator/len(valid):g} ns。",
                                evidence=[sid for sid, _ in valid], kind="arithmetic_observation"))
    if operators:
        top = operators[0]
        conclusions.append(dict(text=f"{top['name']} 的累计 kernel 耗时最长：{top['duration_ns']} ns，共调用 {top['count']} 次。关键路径需结合事件依赖和时间线分析。",
                                evidence=top["source_event_ids"], kind="arithmetic_observation"))
    return dict(selection=selection, scope=scope, step_ids=list(step_ids), status=status, denominator_ns=denominator,
                metrics=metrics, operators=operators, hotspots=hotspots, hotspot_grouping='name_shape_dtype_format', auxiliary=_auxiliary(selected),
                resources=dict(counters=_counter_summary(records, catalog), estimates=estimates),
                communication=dict(model=comm, device=device, host=dict(status="unavailable", scope="host_gloo_separate_clock",
                    reason="本报告未重新推定 host 通信归属；不与设备区间混合", metrics=dict(communication_union_ns=_metric(None, "ns", "host Gloo 单独时钟范围，未计算")))),
                coverage=coverage, conclusions=conclusions,
                pareto=dict(kernel_duration_ns=sum(r["duration_ns"] for r in records), full_group_count=len(operators),
                            final_share_pct=operators[-1]["cumulative_share_pct"] if operators else None,
                            denominator="所选范围完整已匹配且唯一的算子累计执行时间；不是模型设备侧执行耗时"))


def refresh_gap_metrics(report):
    """Recompute gap metrics from saved canonical device members, never cached gaps."""
    rows = report["audit"]["device_events"]
    if len({r["source_event_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated canonical device event identity")
    grouped = defaultdict(list)
    for row in rows:
        if row["scope"] in ("main", "draft"):
            grouped[(row["owner"], row["scope"])].append(row)
    catalog = _EvidenceCatalog()
    catalog.evidence_sets = report["audit"]["evidence_sets"]
    steps = {s["step_id"]: s for s in report["steps"]}
    for sid, step in steps.items():
        for role in ("main", "draft"):
            members = grouped[(sid, role)]
            if set(step["scopes"][role]["source_event_ids"]) != {r["source_event_id"] for r in members}:
                raise ValueError("Saved scope differs from canonical device membership")
            step["scopes"][role].update(_span(members))
        main, draft = step["scopes"]["main"], step["scopes"]["draft"]
        reason = ("main:" + main["reason"] if main["span_ns"] is None else
                  "draft:" + draft["reason"] if draft["span_ns"] is None else
                  "different_device_clocks" if main["clock_id"] != draft["clock_id"] else "")
        signed = draft["start_ns"] - main["end_ns"] if not reason else None
        step.update(main_to_draft_signed_gap_ns=signed,
                    main_to_draft_gap_ns=max(0, signed) if signed is not None else None,
                    main_to_draft_gap_status="same_device_clock" if not reason else "unavailable",
                    main_to_draft_gap_reason=reason)
        step["main_draft_overlap_ns"] = max(0, min(main["end_ns"], draft["end_ns"]) - max(main["start_ns"], draft["start_ns"])) if not reason else None
        step["main_to_draft_gap_evidence"] = main["source_event_ids"] + draft["source_event_ids"] if not reason else []
    definitions = {
        "main_to_draft_gap_ns": "max(0, draft.start − main.end)；start/end 为同 step 同角色全部 forward 成员的最早开始/最晚结束；同设备时钟的 main→draft 阶段包络正向分离；重叠或逆序为0，不累计逐 forward 转换间隙，不是活动空洞",
        "main_internal_gap_ns": "main 设备侧执行耗时 − main 设备活动时间（成员事件区间并集）；不是已证明设备空闲",
        "draft_internal_gap_ns": "draft 设备侧执行耗时 − draft 设备活动时间（成员事件区间并集）；不是已证明设备空闲",
    }
    for view in report["views"]:
        ids = view["step_ids"]
        for key, formula in definitions.items():
            values, excluded, evidence = [], {}, []
            for sid in ids:
                step = steps[sid]
                if key == "main_to_draft_gap_ns":
                    value, reason = step[key], step["main_to_draft_gap_reason"]
                    refs = step["main_to_draft_gap_evidence"]
                else:
                    span = step["scopes"][key.split("_")[0]]
                    value, reason, refs = span["gap_ns"], span["reason"], span["source_event_ids"]
                if value is None:
                    excluded[sid] = reason
                else:
                    values.append(value)
                    evidence.extend(refs)
            view["metrics"][key] = _metric(
                sum(values)/len(values) if values else None, "ns", "Σ 每 step (" + formula + ") / 合格 step 数；概览排除 FIRST",
                denominator=dict(kind="eligible_step_count", value=len(values), unit="step", sum_gap_ns=sum(values) if values else None),
                coverage=dict(selected_step_count=len(ids), eligible_step_count=len(values), excluded_step_ids=list(excluded), excluded_step_reasons=excluded),
                status="partial" if values and excluded else "available" if values else "unavailable",
                evidence=evidence, catalog=catalog)
    report["metadata"]["gap_metrics_version"] = 1
    return report


def _timing_step_rows(steps, events, model, rows, ordered, *, by_step=None):
    """Shared canonical device boundaries for detailed and multi-rank reports."""
    first = ordered[0] if ordered else None
    if by_step is None:
        by_step = defaultdict(list)
        for member in rows:
            by_step[member['owner']].append(member)
    step_rows = {}
    for sid in ordered:
        step = steps[sid]
        host_duration, host_reason = _host_duration(step, events, model["rank_id"])
        row = dict(step_id=sid, is_first=sid == first, phase=step.get("phase", "unknown"),
                   phase_evidence=step.get("phase_evidence", "unknown"), execute_start_ns=str(step["execute_start_ns"]),
                   execute_end_ns=str(step["execute_end_ns"]), source_event_id=step["source_event_id"],
                   host_duration_ns=host_duration, host_duration_reason=host_reason,
                   host_output_event_id=step.get("output_event_id"), completeness=step.get("completeness", "unknown"),
                   excluded_from_complete_latency=step.get("excluded_from_complete_latency", True), scopes={})
        for scope in ("model", "main", "draft"):
            members = [r for r in by_step[sid] if r["scope"] in (("main", "draft") if scope == "model" else (scope,))]
            span = _span(members)
            row["scopes"][scope] = dict(**span, source_event_ids=[r["source_event_id"] for r in members],
                role_verified=bool(members) and all(r["role_verified"] for r in members),
                role_evidence=sorted({str(v) for r in members for v in r["role_evidence"]}))
            row[scope+"_span_ns"] = span["span_ns"]
            row[scope+"_start_ns"] = str(span["start_ns"]) if span["start_ns"] is not None else None
            row[scope+"_end_ns"] = str(span["end_ns"]) if span["end_ns"] is not None else None
        row["clock_status"] = row["scopes"]["model"]["reason"] or "single_device_clock"
        row["clock_id"] = row["scopes"]["model"]["clock_id"]
        main, draft = row["scopes"]["main"], row["scopes"]["draft"]
        same_clock = main["clock_id"] is not None and main["clock_id"] == draft["clock_id"]
        gap = draft["start_ns"] - main["end_ns"] if same_clock else None
        row.update(main_to_draft_signed_gap_ns=gap, main_to_draft_gap_ns=max(0, gap) if gap is not None else None,
                   main_draft_overlap_ns=max(0, min(main["end_ns"], draft["end_ns"]) - max(main["start_ns"], draft["start_ns"])) if same_clock else None,
                   main_to_draft_gap_status="same_device_clock" if same_clock else "unavailable",
                   main_to_draft_gap_evidence=main["source_event_ids"]+draft["source_event_ids"] if same_clock else [])
        step_rows[sid] = row
    return step_rows


def build_report(events, model, kernel_path, *, hardware, estimator, communication_config=None, _context=None):
    """Build immutable-input workload data; never infer/reassign canonical ownership."""
    from .analysis_context import prepare
    context = prepare(events, model, communication_config, _context)
    steps, device_events, forwards = context.tables
    config, ordered = context.config, context.ordered
    first = ordered[0] if ordered else None
    rows = context.rows
    catalog = _EvidenceCatalog()
    kernels = context.kernels(kernel_path, hardware, catalog, estimator)
    step_rows = context.timing_rows()
    kernel_index = defaultdict(list)
    for ordinal, kernel in enumerate(kernels):
        if kernel['status'] == 'matched':
            kernel_index[kernel['source_event_id']].append((ordinal, kernel))
    overview_ids = set(ordered[1:])
    overview_rows = [row for row in rows if row['owner'] in overview_ids]
    views = []
    for selection, ids in [("overview", ordered[1:])] + [(sid, [sid]) for sid in ordered]:
        selection_rows = overview_rows if selection == 'overview' else context.by_step[selection]
        device_communication = _communication(selection_rows, ids, 'whole_step_device', config, catalog)
        for scope in ('model', 'main', 'draft'):
            views.append(_view(selection, scope, ids, step_rows, selection_rows,
                kernels, hardware, config, catalog, kernel_index=kernel_index, device_communication=device_communication))
    matched = {r["source_event_id"] for r in kernels if r["status"] == "matched"}
    semantics = canonical_semantics(steps, forwards, ordered, forwards)
    audit = dict(device_events=rows, evidence_sets=catalog.evidence_sets, estimator_sources=catalog.estimator_sources,
        native_counter_fields=sorted({key for row in kernels for key in row["raw"] if key and (key.startswith(("aic_", "aiv_")) or key in ("aicore_time(us)", "cube_utilization(%)"))}),
        raw_trace_decimal_encoding="exact_decimal_strings_preserve_fractional_microseconds",
        reference_policy="evidence:<id> resolves in audit.evidence_sets; estimator-source:<id> resolves in audit.estimator_sources; kernel counter values occur once in kernels[].raw",
        kernel_status_counts=dict(Counter(r["status"] for r in kernels)),
        unmatched_device_event_ids=[r["source_event_id"] for r in rows if r["source_event_id"] not in matched],
        excluded_model_event_ids=[r["source_event_id"] for r in rows if r["owner"] is None or r["scope"] is None],
        membership_reason_counts=dict(Counter(r["membership_reason"] for r in rows if r["membership_reason"])),
        canonical_issues=deepcopy(model["issues"]), missing_evidence=deepcopy(model["missing_evidence"]),
        matching_policy="full_csv; stream+name+start_ns(±1)+duration_ns(±1); Task ID/Model ID when both present; reject all duplicate CSV matches and ambiguous device matches",
        source_device_event_count=len(rows), source_kernel_row_count=len(kernels), validated=True)
    report = dict(schema_version=1, metadata=dict(rank_id=model["rank_id"], trace_digest=model["trace_digest"],
        first_step_id=first, overview_step_ids=ordered[1:], step_count=len(ordered), phase=semantics["phase"],
        default_selection="overview", default_scope="model", association_rules_version=2,
        hardware_default_assumption=hardware.get("default_assumption", hardware.get("is_default_assumption",
            hardware.get("source") != "user_supplied_specification")),
        hardware_evidence="硬件规格来自传入配置；默认规格是显式假设，不是采集硬件证明",
        reference_report_factors_used=False, config_hash=config.config_hash, effective_communication_config=config.snapshot,
        duration_policy="overview 为 FIRST 之外逐 step 所选设备侧执行耗时均值；FIRST 按 execute_start_ns 最早确定",
        completeness="partial_observation_not_certified", role_verified=semantics["role_verified"]),
        hardware=deepcopy(hardware), steps=deepcopy(list(step_rows.values())), views=views, kernels=kernels, audit=audit,
        policies=dict(first="最早 execute_start_ns 的 canonical step 单独展示，overview 的耗时/算子/资源/通信全部排除 FIRST",
            scope="model 仅为 canonical main_candidate 与 draft_mtp_candidate 唯一非冲突成员；graph_unknown 不计入 model",
            membership="只读 canonical IDs；不重新关联，不按 slot、组长度、CPU 时间窗口或顺序猜测模型身份",
            completeness="保留部分观测并明确缺口；不自动剔除慢 step，不宣称完整采集",
            clock="每 step 每设备 pid/显式 device ID 独立；缺失或多设备时钟不生成混合设备侧执行耗时；host 单列",
            counters="CSV 原生计数器保留值、有效/缺失计数和求和；聚合语义未经验证，不外推整芯片利用率",
            estimates="仅对已支持且匹配的唯一 kernel 累加；覆盖率是 kernel 数/时长覆盖率，不是 FLOPs 覆盖率",
            percentages="kernel_share_pct 分母为已纳入算子累计执行时间；span_ratio_pct 分母为逐 step 模型设备侧执行耗时之和，可超过100%",
            unavailable="MFU、网络实测速率、实际 HBM 流量及 token 吞吐无足够证据，保持 null"))
    report['drilldown'] = context.drilldown(kernels, hardware, catalog)
    return _jsonable(refresh_gap_metrics(report))
