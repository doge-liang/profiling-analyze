"""Offline, rank-local evidence timeline for a validated schema-1 association model.

``analyze(events, associations, directory, step_ids=None)`` never changes its
inputs. CSV timestamps are original integer nanoseconds. Trace Event timestamps
are microseconds after integer-nanosecond rebasing; host/device clocks are *not*
calibrated by this display operation. Association artifacts remain authoritative.
"""
import bisect
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from .attribution import bounds, timestamp
from .step_statistics import canonical_semantics, runtime_confirmation_summary

ARTIFACTS = (
    "timeline.html", "timeline_trace.json", "timeline_stages.csv",
    "timeline_summary.csv", "timeline_gaps.csv", "timeline_relations.csv",
    "timeline_diagnostics.csv", "timeline_metadata.json",
)
CLOCK_WARNING = "主机/NPU 原始时钟未校准；共用显示原点不证明跨时钟可比，不计算跨侧延迟。"
RUNTIME_PHASE_WARNING = "源码+执行分支确认decode执行路径，不证明请求token阶段/warmup"
VERIFIED_ROLE_LABELS = {
    "main_candidate": "main FORWARD（源码角色确认；设备成员归属仍为推定/部分观测）",
    "draft_mtp_candidate": "DSpark / draft FORWARD（源码角色确认；设备成员归属仍为推定/部分观测）",
}
EXPECTED = ("execute", "sample", "output", "prepare_inputs", "attention_metadata",
            "compute_logits", "sampler", "rejection", "propose", "async_copy",
            "main_forward", "dspark_forward")
OPTIONAL_STAGES = {"tokenizer": "Tokenizer", "scheduler": "Scheduler", "detokenizer": "DeTokenizer"}
OPTIONAL_MISSING = "未采集到或不在关联范围，非0；不表示未执行"
LABELS = {
    **OPTIONAL_STAGES,
    "execute": "主机 execute_model", "sample": "主机 sample_tokens",
    "dp_sync_main": "Host Target DP 元数据同步",
    "dp_sync_draft": "Host Draft DP 元数据同步",
    "output": "主机 get_output", "prepare_inputs": "主机输入准备",
    "attention_metadata": "主机注意力 metadata", "compute_logits": "主机 compute_logits",
    "sampler": "主机 sampler", "rejection": "主机 rejection",
    "propose": "主机 propose", "async_copy": "主机异步输出上下文拷贝调用（不代表设备完成）",
    "replay": "主机 graph replay", "dspark_call": "主机 DSpark forward 调用",
    "evidence": "主机关联证据", "main_candidate": "main 候选 FORWARD",
    "draft_mtp_candidate": "DSpark / draft 候选 FORWARD（MTP 未验证）",
    "graph_synchronization_management": "graph 同步管理执行区间（非模型 FORWARD；设备归属仍为推定/部分观测）",
    "graph_unknown": "辅助/未知 graph FORWARD（非 main/MTP）",
    "all_associated_device": "全部唯一归属设备执行区间（非模型边界）",
    "model_forward": "模型 FORWARD 联合集合（仅 main + DSpark 候选）",
    "async_output_construct": "主机异步输出构造（含拷贝提交，不代表设备完成）",
}
_STAGE_FIELDS = (
    "stage_id", "cpu_step_ids", "device_forward_ids", "kind", "stage", "name",
    "phase", "phase_evidence", "execution_contract", "request_phase",
    "role", "semantic_role", "role_verified", "role_verification_scope", "role_evidence", "domain", "pid", "tid", "stream",
    "start_ns", "end_ns", "duration_ns", "busy_union_ns", "uncovered_ns",
    "operator_sum_ns", "event_count", "source_event_ids", "first_event_ids",
    "last_event_ids", "association_confidence", "evidence", "membership_status",
    "included_in_step_aggregates", "completeness", "clock_comparability",
)


def _json(value, *, ensure_ascii=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, separators=(",", ":"), default=str)


_TRACE_LABELS = {
    CLOCK_WARNING: "Host/NPU clocks are not calibrated; shared display origin is not clock alignment. No cross-clock latency is computed.",
    RUNTIME_PHASE_WARNING: "Source and observed execution branch confirm the decode execution path, not the request token phase or warmup status.",
    VERIFIED_ROLE_LABELS["main_candidate"]: "main FORWARD (source model role confirmed; device membership remains inferred/partial)",
    VERIFIED_ROLE_LABELS["draft_mtp_candidate"]: "DSpark / draft FORWARD (source model role confirmed; device membership remains inferred/partial)",
    OPTIONAL_MISSING: "Not captured or outside associated scope; not zero and not proof of non-execution.",
    **{label: "Host " + stage for stage, label in LABELS.items()},
    LABELS["main_candidate"]: "main candidate FORWARD",
    LABELS["draft_mtp_candidate"]: "DSpark / draft candidate FORWARD (MTP semantics unverified)",
    LABELS["graph_synchronization_management"]: "Graph synchronization management span (not model FORWARD; device membership remains inferred/partial)",
    LABELS["graph_unknown"]: "Auxiliary / unknown graph (not main/MTP)",
    LABELS["all_associated_device"]: "All uniquely associated device activity span (not model boundary)",
    LABELS["model_forward"]: "Model FORWARD union span (main + DSpark candidates only)",
    "设备汇总 ": "Device summary ", "主机 ": "Host ",
    "未归属/冲突": "Unassigned/conflict", "证据锚点": "Evidence anchor",
    " · ": " | ",
}


def trace_viewer_value(value):
    """Keep parsed strings ASCII: Insight 8.3 can corrupt UTF-8 detail responses.

    Unknown Unicode is reversibly escaped as literal text, not removed. Chinese
    HTML, CSV, source names and the association artifact remain unchanged.
    """
    if isinstance(value, str):
        if value in _TRACE_LABELS:
            value = _TRACE_LABELS[value]
        elif value.startswith(("设备汇总 ", "主机 ", "NPU ", "host · ", "device · ", "device_summary · ")):
            for prefix in ("设备汇总 ", "主机 "):
                if value.startswith(prefix):
                    value = _TRACE_LABELS[prefix] + value[len(prefix):]
            for marker in (" · ", "未归属/冲突", "证据锚点"):
                value = value.replace(marker, _TRACE_LABELS[marker])
        return value.encode("ascii", errors="backslashreplace").decode("ascii")
    if isinstance(value, dict):
        # Preserve arbitrary keys losslessly; human-friendly translation is for values.
        return {str(k).encode("ascii", errors="backslashreplace").decode("ascii"):
                trace_viewer_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [trace_viewer_value(v) for v in value]
    return value


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items() if key in fields})


def _metrics(records):
    if not records:
        return None, []
    if len({r.get("pid") for r in records}) > 1:
        return dict(start_ns=None, end_ns=None, duration_ns=None, busy_union_ns=None,
                    uncovered_ns=None, operator_sum_ns=sum(r["end_ns"]-r["start_ns"] for r in records),
                    event_count=len(records), first_event_ids=[], last_event_ids=[]), []
    intervals = sorted((r["start_ns"], r["end_ns"]) for r in records)
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    start, end = merged[0][0], merged[-1][1]
    busy = sum(b-a for a, b in merged)
    return dict(start_ns=start, end_ns=end, duration_ns=end-start, busy_union_ns=busy,
                uncovered_ns=end-start-busy, operator_sum_ns=sum(b-a for a, b in intervals),
                event_count=len(records),
                first_event_ids=[r["source_event_id"] for r in records if r["start_ns"] == start],
                last_event_ids=[r["source_event_id"] for r in records if r["end_ns"] == end]), merged


def _optional_visibility(groups, observed_counts):
    result = {}
    for key, label in OPTIONAL_STAGES.items():
        observed = groups.get(key, [])
        associated = [r for r in observed if r["included_in_step_aggregates"]]
        metric, _ = _metrics(associated)
        result[key] = dict(label=label,
                           status="observed_associated" if associated else "not_observed_or_out_of_association_scope",
                           message="已观测且有唯一关联；不代表请求全流程完整" if associated else OPTIONAL_MISSING,
                           observed_in_trace_count=observed_counts.get(key, 0),
                           visible_event_count=len(observed), associated_event_count=len(associated),
                           measured_busy_union_ns=metric["busy_union_ns"] if metric else None,
                           source_event_ids=[r["source_event_id"] for r in associated])
    return result


def _host_stage(name):
    normalized = name.replace("\\", "/").lower()
    function = normalized.rsplit(": ", 1)[-1]
    if normalized in OPTIONAL_STAGES:
        return normalized
    filename = normalized.rsplit("/", 1)[-1].split("(", 1)[0]
    tokenizer_source = "tokenizer" in filename or filename.startswith("tokenization_")
    if (tokenizer_source and function in ("decode", "batch_decode", "detokenize")
            or filename.startswith("detokenizer") and function in ("update", "detokenize")):
        return "detokenizer"
    if tokenizer_source and function in ("tokenize", "encode", "encode_plus", "batch_encode_plus", "__call__"):
        return "tokenizer"
    if filename.startswith("scheduler") and function in ("schedule", "_schedule"):
        return "scheduler"
    if function == "_prepare_inputs":
        return "prepare_inputs"
    if "metadata" in function and ("attn" in function or "attention" in function):
        return "attention_metadata"
    if function == "compute_logits":
        return "compute_logits"
    if "rejection_sampler" in normalized or function.startswith("rejection"):
        return "rejection"
    if ("sampler.py(" in normalized or "/sampler/" in normalized) and function in ("forward", "sample", "__call__"):
        return "sampler"
    if function in ("propose", "propose_draft_token_ids", "_propose_draft_token_ids"):
        return "propose"
    if "dspark.py(" in normalized and function == "forward":
        return "dspark_call"
    if "graphs.py(" in normalized and function == "replay":
        return "replay"
    if "async" in function and "copy" in function:
        return "async_copy"
    if (function in ("copy_to_cpu", "_copy_to_cpu", "aten::copy_", "aten::_to_copy")
            or function.startswith("<built-in method copy_ of ")
            or function.startswith("<built-in method to of ")):
        return "copy_call_candidate"
    if function in ("execute_model", "sample_tokens") and "model_runner_v1.py(" in normalized:
        return "execute" if function == "execute_model" else "sample"
    if function == "get_output" and "gpu_model_runner.py(" in normalized:
        return "output"
    return None


class _Contexts:
    """Interval index: inspect actual overlaps, not every step for every event."""
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda row: (row[0], row[1]))
        self.starts = [row[0] for row in self.rows]
        self.prefix_end = []
        end = -float("inf")
        for _, right, _ in self.rows:
            end = max(end, right)
            self.prefix_end.append(end)

    def containing(self, left, right):
        pos = bisect.bisect_right(self.starts, left)-1
        result = []
        while pos >= 0 and self.prefix_end[pos] >= right:
            start, end, item = self.rows[pos]
            if start <= left < end and right <= end:
                result.append(item)
            pos -= 1
        return result


def analyze(events, associations, directory, *, step_ids=None):
    """Write an offline HTML viewer, portable Trace Event JSON and measured CSVs.

    ``events`` is the complete trace list and ``associations`` its already
    validated schema-1 artifact. ``step_ids`` accepts canonical IDs (or ``all``).
    A filter never hides unassigned/conflicting evidence. No association, phase,
    boundary or canonical ID is rewritten; no end-to-end latency is certified.
    The returned metadata is also written to ``timeline_metadata.json``.
    """
    if associations.get("schema_version") != 1:
        raise ValueError("timeline requires validated association schema_version=1")
    steps = associations.get("steps", [])
    step_by_id = {s["cpu_step_id"]: s for s in steps}
    if len(step_by_id) != len(steps):
        raise ValueError("duplicate canonical cpu_step_id")
    if step_ids is None or step_ids == "all":
        selected = set(step_by_id)
    else:
        selected = {step_ids} if isinstance(step_ids, str) else set(step_ids)
        if selected == {"all"}:
            selected = set(step_by_id)
        if selected - step_by_id.keys():
            raise ValueError("unknown canonical step IDs: " + ", ".join(sorted(selected - step_by_id.keys())))
    rank = str(associations.get("rank_id", "local"))
    prefix = rank + ":event:"
    diagnostics = []
    counts = Counter()

    def diagnostic(kind, reason, ids=(), owners=(), **extra):
        diagnostics.append(dict(kind=kind, reason=reason, source_event_ids=list(ids),
                                cpu_step_ids=list(owners), **extra))

    def source_index(ident):
        if not isinstance(ident, str) or not ident.startswith(prefix):
            return None
        try:
            index = int(ident[len(prefix):])
        except ValueError:
            return None
        return index if 0 <= index < len(events) else None

    def event_id(index):
        return prefix + str(index)

    def visible(owners):
        return not owners or len(owners) != 1 or bool(selected.intersection(owners))

    cached_bounds = {}

    def event_bounds(index):
        if index not in cached_bounds:
            cached_bounds[index] = bounds(events[index])
        return cached_bounds[index]

    process_names, thread_names, python_ids = {}, {}, {}
    host_candidates, device_indices = {}, []
    origin = None
    for index, event in enumerate(events):
        args = event.get("args", {})
        if "ts" in event:
            start = timestamp(event["ts"])
            origin = start if origin is None else min(origin, start)
        if event.get("ph") == "M":
            if event.get("name") == "process_name":
                process_names[event.get("pid")] = str(args.get("name", event.get("pid")))
            elif event.get("name") == "thread_name":
                thread_names[(event.get("pid"), event.get("tid"))] = str(args.get("name", event.get("tid")))
        if event.get("ph") != "X":
            continue
        if "Physic Stream Id" in args:
            device_indices.append(index)
            continue
        if "Python id" in args:
            key = (event.get("pid"), event.get("tid"), str(args["Python id"]))
            python_ids[key] = index if key not in python_ids else None
        stage = _host_stage(event.get("name", ""))
        if stage:
            host_candidates[index] = stage
    origin = 0 if origin is None else origin
    counts["duplicate_python_identity_scopes"] = sum(value is None for value in python_ids.values())

    roots = defaultdict(list)
    contexts = defaultdict(list)
    for step in steps:
        sid = step["cpu_step_id"]
        for stage, key, confidence in (
            ("execute", "source_event_id", "evidence_linked"),
            ("sample", "sample_event_id", step.get("sample_association", "unknown")),
            ("output", "output_event_id", step.get("output_association", "unknown")),
        ):
            ident = step.get(key)
            index = source_index(ident)
            if index is None or events[index].get("ph") != "X":
                if ident:
                    diagnostic("missing_source", "canonical_host_event_not_available", [ident], [sid])
                continue
            quality = "inferred" if "inferred" in confidence else confidence
            context = dict(cpu_step_id=sid, stage=stage, index=index, quality=quality)
            roots[index].append(context)
            host_candidates[index] = stage
            e = events[index]
            contexts[(e.get("pid"), e.get("tid"))].append((*event_bounds(index), context))
    context_indexes = {key: _Contexts(value) for key, value in contexts.items()}
    from .dp_sync import build_dp_sync
    dp_sync = build_dp_sync(events, associations)
    sync_anchor_by_index = {}
    for anchor in dp_sync['anchors']:
        if anchor['status'] != 'available':
            continue
        index = source_index(anchor['source_event_id'])
        if index is None:
            continue
        stage = 'dp_sync_' + anchor['role']
        sync_anchor_by_index[index] = anchor
        host_candidates[index] = stage
        roots[index] = [dict(cpu_step_id=anchor['step_id'], stage=stage, index=index, quality='inferred')]

    forward_by_id = {f["device_forward_id"]: f for f in associations.get("forwards", [])}
    if len(forward_by_id) != len(associations.get("forwards", [])):
        raise ValueError("duplicate canonical device_forward_id")
    membership = defaultdict(set)
    for fid, forward in forward_by_id.items():
        members = forward.get("member_indices")
        if members is None:
            members = [source_index(ident) for ident in forward.get("member_event_ids", [])]
        for index in members:
            if index is not None:
                membership[index].add(fid)
    device_rows = {}
    for row in associations.get("events", []):
        index = row["source_index"]
        if index in device_rows:
            raise ValueError("duplicate canonical device source_index")
        device_rows[index] = row
    records, device_by_index, by_step = {}, {}, defaultdict(list)
    for index in device_indices:
        e = events[index]
        row = device_rows.get(index, {})
        owners = list(row.get("cpu_step_ids", []))
        fids = sorted(set(row.get("device_forward_ids", [])) | membership[index])
        quality = row.get("association_confidence", "unknown")
        conflict = (len(fids) > 1 or len(owners) > 1 or quality in ("conflict", "shared"))
        for fid in fids:
            forward = forward_by_id.get(fid, {})
            if (len(forward.get("cpu_step_ids", [])) > 1
                    or forward.get("association_confidence") in ("conflict", "shared")
                    or forward.get("step_association_confidence") in ("conflict", "shared")):
                conflict = True
        eligible = (len(owners) == 1 and owners[0] in step_by_id
                    and not conflict and quality not in ("unknown", ""))
        status = "conflict_or_shared" if conflict else "unique" if eligible else "unassigned"
        if not row:
            diagnostic("unassigned", "device_event_missing_from_associations", [event_id(index)])
        if conflict:
            diagnostic("conflict", "excluded_from_step_aggregates_shared_or_conflicting_membership", [event_id(index)], owners)
        if not visible(owners) and eligible:
            counts["excluded_device_events_by_step_filter"] += 1
            continue
        left, right = event_bounds(index)
        if row and (row.get("start_ns", left), row.get("end_ns", right)) != (left, right):
            raise ValueError("canonical device bounds do not match source trace")
        role = forward_by_id.get(fids[0], {}).get("role", "unknown") if len(fids) == 1 else "unknown"
        record = dict(source_index=index, source_event_id=row.get("event_id", event_id(index)),
                      name=e.get("name", ""), domain="device", kind="device_event", stage="device_activity",
                      pid=e.get("pid"), tid=e.get("tid"), stream=e["args"]["Physic Stream Id"],
                      start_ns=left, end_ns=right, duration_ns=right-left, cpu_step_ids=owners,
                      device_forward_ids=fids, role=role, phase=step_by_id.get(owners[0], {}).get("phase", "unknown") if len(owners) == 1 else "unknown",
                      association_confidence=quality, evidence=row.get("association_evidence", []),
                      membership_status=status, included_in_step_aggregates=eligible,
                      source_cat=e.get("cat", ""), task_type=e["args"].get("Task Type"),
                      model_id=e["args"].get("Model Id"), task_id=e["args"].get("Task Id"),
                      connection_id=e["args"].get("connection_id"), clock_comparability="unverified")
        record.update(canonical_semantics(step_by_id, forward_by_id, owners, fids))
        record["role"] = role
        records[index] = device_by_index[index] = record
        if eligible:
            by_step[owners[0]].append(record)
    for index, row in device_rows.items():
        if not (0 <= index < len(events)) or "Physic Stream Id" not in events[index].get("args", {}):
            diagnostic("missing_source", "canonical_device_event_not_available", [row.get("event_id")], row.get("cpu_step_ids", []))

    # Higher-level chains have explicit endpoint semantics. Intermediate IDs are
    # evidence, not an ordered list of causal arrows (some are Python ancestors).
    relation_specs, chain_owners = [], defaultdict(set)
    async_contexts = defaultdict(list)
    chain_endpoints = {
        "execute_sample_state": (0, 1), "runtime_connection": (-2, -1),
        "graph_activation": (0, 1), "output_event_object": (2, 3),
        "draft_python_parent": (-1, 0),
    }
    for chain in associations.get("association_chains", []):
        kind = chain.get("kind")
        owners = chain.get("cpu_step_ids", [])
        if kind not in chain_endpoints or not visible(owners):
            counts["excluded_chain_relations_dense_or_filtered"] += 1
            continue
        indices = chain.get("source_indices") or [source_index(ident) for ident in chain.get("source_event_ids", [])]
        a, b = chain_endpoints[kind]
        if len(indices) < max(abs(a) if a < 0 else a+1, abs(b) if b < 0 else b+1):
            diagnostic("missing_relation", "chain_endpoint_missing", chain.get("source_event_ids", []), owners)
            continue
        if kind == "output_event_object" and len(indices) > 1:
            constructor = indices[1]
            if constructor is not None and 0 <= constructor < len(events) and events[constructor].get("ph") == "X":
                host_candidates[constructor] = "async_output_construct"
                chain_owners[constructor].update(owners)
                event = events[constructor]
                async_contexts[(event.get("pid"), event.get("tid"))].append(
                    (*event_bounds(constructor), [dict(cpu_step_id=sid, stage="async_output_construct", index=constructor, quality="inferred") for sid in owners]))
        source, target = indices[a], indices[b]
        if any(i is None or not (0 <= i < len(events)) or "ts" not in events[i] for i in (source, target)):
            diagnostic("missing_relation", "chain_endpoint_not_in_trace", chain.get("source_event_ids", []), owners)
            continue
        for i in (source, target):
            if events[i].get("ph") == "X" and "Physic Stream Id" not in events[i].get("args", {}):
                host_candidates.setdefault(i, "evidence")
                chain_owners[i].update(owners)
        relation_specs.append(dict(relation_id=chain.get("chain_id", "chain:"+str(len(relation_specs))),
                                   kind=kind, source=source, target=target, cpu_step_ids=list(owners),
                                   association_confidence=chain.get("quality", "unknown"),
                                   evidence=chain.get("reason", ""), evidence_event_ids=chain.get("source_event_ids", [])))

    async_context_indexes = {key: _Contexts(value) for key, value in async_contexts.items()}
    ancestry_cache = {}

    def parent_context(index):
        trail, seen = [], set()
        current = index
        while current not in ancestry_cache and current not in roots:
            if current in seen:
                result = ([], "python_parent_cycle")
                break
            seen.add(current)
            trail.append(current)
            event = events[current]
            parent_id = event.get("args", {}).get("Python parent id")
            if parent_id is None:
                result = ([], "no_parent_context")
                break
            key = (event.get("pid"), event.get("tid"), str(parent_id))
            if key not in python_ids:
                result = ([], "parent_not_recorded")
                break
            parent = python_ids[key]
            if parent is None:
                result = ([], "reused_python_parent_identity")
                break
            left, right = event_bounds(current)
            pl, pr = event_bounds(parent)
            if not (pl <= left and right <= pr):
                result = ([], "python_parent_interval_mismatch")
                break
            current = parent
        else:
            result = (roots[current], "python_parent_chain") if current in roots else ancestry_cache[current]
        for item in trail:
            ancestry_cache[item] = result
        return result

    for index, stage in host_candidates.items():
        e = events[index]
        left, right = event_bounds(index)
        if stage == "copy_call_candidate":
            copy_context = async_context_indexes.get((e.get("pid"), e.get("tid")))
            matched = copy_context.containing(left, right) if copy_context else []
            if len(matched) != 1 or len(matched[0]) != 1:
                counts["excluded_copy_calls_without_unique_async_output_context"] += 1
                continue
            contexts_found, evidence, stage = matched[0], "canonical_async_output_constructor_same_thread_copy_call", "async_copy"
        else:
            contexts_found, evidence = parent_context(index)
        if index in roots:
            contexts_found, evidence = roots[index], "canonical_host_event_id"
        if not contexts_found and evidence in ("no_parent_context", "parent_not_recorded"):
            context_index = context_indexes.get((e.get("pid"), e.get("tid")))
            contexts_found = context_index.containing(left, right) if context_index else []
            evidence = "validated_same_phase_thread_containment" if contexts_found else evidence
        owners = sorted({c["cpu_step_id"] for c in contexts_found} | chain_owners[index])
        conflict = len(owners) > 1 or len(contexts_found) > 1
        quality = ("unknown" if any(str(c["quality"]).startswith("unknown") for c in contexts_found)
                   else "inferred" if any(c["quality"] == "inferred" for c in contexts_found) else "evidence_linked")
        if not contexts_found and chain_owners[index]:
            quality, evidence = "inferred", "canonical_chain_endpoint"
        if not owners or conflict:
            quality = "conflict" if conflict else "unknown"
            diagnostic(quality, evidence, [event_id(index)], owners)
        if not visible(owners) and not conflict and quality != "unknown":
            counts["excluded_host_events_by_step_filter"] += 1
            continue
        record = dict(source_index=index, source_event_id=event_id(index), name=e.get("name", ""),
                      domain="host", kind="host_event", stage=stage, pid=e.get("pid"), tid=e.get("tid"), stream=None,
                      start_ns=left, end_ns=right, duration_ns=right-left, cpu_step_ids=owners, device_forward_ids=[],
                      role="observed_host_call", phase=step_by_id.get(owners[0], {}).get("phase", "unknown") if len(owners) == 1 else "unknown",
                      association_confidence=quality, evidence=evidence,
                      membership_status="conflict_or_shared" if conflict else "unique" if owners and quality != "unknown" else "unassigned",
                      included_in_step_aggregates=bool(owners) and not conflict and quality != "unknown",
                      source_cat=e.get("cat", ""), clock_comparability="unverified")
        semantics = canonical_semantics(step_by_id, forward_by_id, owners)
        semantics.pop("role")
        record.update(semantics)
        if index in sync_anchor_by_index:
            anchor = sync_anchor_by_index[index]
            record.update(role=anchor['role'], semantic_role=stage, role_verified=True,
                          role_evidence=anchor['parent_chain'],
                          role_verification_scope='Host DP metadata synchronization; device membership unchanged')
        records[index] = record
        if evidence == "python_parent_chain" and len(contexts_found) == 1 and not conflict:
            parent = contexts_found[0]["index"]
            if parent != index:
                relation_specs.append(dict(relation_id="parent:"+str(index), kind="python_parent_chain",
                                           source=parent, target=index, cpu_step_ids=owners,
                                           association_confidence=quality, evidence=evidence,
                                           evidence_event_ids=[event_id(parent), event_id(index)]))

    stages, gaps, derived = [], [], []
    for record in records.values():
        if record["domain"] == "host":
            stages.append(dict(record, stage_id=record["source_event_id"], source_event_ids=[record["source_event_id"]],
                               busy_union_ns=record["duration_ns"], uncovered_ns=0,
                               operator_sum_ns=None, event_count=1, completeness="observed_host_interval_only"))

    def add_span(stage_id, members, owners, fids, stage, role, quality, evidence, eligible):
        pid_members = defaultdict(list)
        for member in members:
            pid_members[member["pid"]].append(member)
        if len(pid_members) > 1:
            for pid, scoped in pid_members.items():
                add_span(stage_id+":pid:"+str(pid), scoped, owners, fids, stage, role, quality,
                         evidence, eligible)
            diagnostic("clock_scope", "multi_pid_span_split_without_cross_clock_union", owners=owners,
                       device_forward_ids=fids)
            return
        metrics, merged = _metrics(members)
        if not metrics:
            return
        pids = list(dict.fromkeys(r["pid"] for r in members))
        semantics = canonical_semantics(step_by_id, forward_by_id, owners, fids)
        semantics.pop("role")
        name = (VERIFIED_ROLE_LABELS.get(role, LABELS.get(role, stage)) if semantics["role_verified"]
                else LABELS.get(role, stage))
        if role == "graph_unknown" and semantics["semantic_role"] == "graph_synchronization_management":
            name = LABELS["graph_synchronization_management"]
        span = dict(stage_id=stage_id, name=name, kind="device_span", stage=stage,
                    domain="device_summary", cpu_step_ids=list(owners), device_forward_ids=list(fids),
                    role=role, **semantics, pid=pids[0] if len(pids) == 1 else None,
                    tid=None, stream=None, source_event_ids=[r["source_event_id"] for r in members],
                    association_confidence=quality, evidence=evidence, included_in_step_aggregates=eligible,
                    membership_status="unique" if eligible else "unassigned_or_conflict",
                    completeness="partial_observation", clock_comparability="unverified", **metrics)
        stages.append(span)
        derived.append(dict(span, segments=merged))
        for previous, following in zip(merged, merged[1:]):
            if following[0] > previous[1]:
                gaps.append(dict(stage_id=stage_id, cpu_step_ids=list(owners), role=role,
                                 start_ns=previous[1], end_ns=following[0], duration_ns=following[0]-previous[1],
                                 meaning="所选成员无观测活动；不代表全设备空闲/等待"))

    for fid, forward in forward_by_id.items():
        owners = forward.get("cpu_step_ids", [])
        members = [device_by_index[i] for i in dict.fromkeys(forward.get("member_indices", [])) if i in device_by_index]
        if not forward.get("member_indices") and forward.get("member_event_ids"):
            members = [device_by_index[i] for ident in dict.fromkeys(forward["member_event_ids"]) if (i := source_index(ident)) in device_by_index]
        if not members:
            if visible(owners):
                diagnostic("missing_stage", "forward_has_no_visible_observed_members", forward.get("member_event_ids", []), owners,
                           device_forward_id=fid)
            continue
        expected_member_count = len(set(forward.get("member_indices", forward.get("member_event_ids", []))))
        eligible = (len(owners) == 1 and len(members) == expected_member_count
                    and all(r["included_in_step_aggregates"] and r["cpu_step_ids"] == owners for r in members))
        add_span(fid, members, owners, [fid], "forward", forward.get("role", "unknown"),
                 forward.get("step_association_confidence", forward.get("association_confidence", "unknown")),
                 forward.get("evidence", ""), eligible)

    # Export a small, explicitly declared subset of dense flows: first/last
    # members per step/forward/pid/stream. Actual device events are never sampled.
    boundaries = defaultdict(lambda: [None, None])
    for record in device_by_index.values():
        key = (tuple(record["cpu_step_ids"]), tuple(record["device_forward_ids"]), record["pid"], str(record["stream"]))
        first, last = boundaries[key]
        if first is None or record["start_ns"] < first["start_ns"]:
            first = record
        if last is None or record["end_ns"] > last["end_ns"]:
            last = record
        boundaries[key] = [first, last]
    boundary_indices = {r["source_index"] for pair in boundaries.values() for r in pair}
    for link_number, link in enumerate(associations.get("flow_links", [])):
        source, target = link.get("source_index"), link.get("device_index")
        if target not in boundary_indices or source is None or not (0 <= source < len(events)):
            counts["excluded_dense_or_filtered_flow_links"] += 1
            continue
        relation_specs.append(dict(relation_id="flow:"+str(link_number), kind="explicit_device_flow",
                                   source=source, target=target, cpu_step_ids=link.get("cpu_step_ids", []),
                                   association_confidence="evidence_linked", evidence=link.get("evidence", ""),
                                   evidence_event_ids=[link.get("source_event_id"), link.get("target_event_id"), link.get("device_event_id")]))

    summary = []
    optional_observed_counts = Counter(stage for stage in host_candidates.values() if stage in OPTIONAL_STAGES)
    optional_records = defaultdict(list)
    host_by_step = defaultdict(lambda: defaultdict(list))
    for record in records.values():
        if record["domain"] == "host" and record["stage"] in OPTIONAL_STAGES:
            optional_records[record["stage"]].append(record)
        if record["domain"] == "host" and record["included_in_step_aggregates"]:
            host_by_step[record["cpu_step_ids"][0]][record["stage"]].append(record)
    forward_stages = defaultdict(list)
    for stage in derived:
        if stage["included_in_step_aggregates"]:
            forward_stages[stage["cpu_step_ids"][0]].append(stage)
    for step in steps:
        sid = step["cpu_step_id"]
        if sid not in selected:
            continue
        groups = host_by_step[sid]
        forward_rows = forward_stages[sid]
        observed = set(groups)
        if any(r["role"] == "main_candidate" for r in forward_rows):
            observed.add("main_forward")
        if any(r["role"] == "draft_mtp_candidate" for r in forward_rows):
            observed.add("dspark_forward")
        missing = [key for key in EXPECTED if key not in observed]
        row = dict(cpu_step_id=sid, phase=step.get("phase", "unknown"),
                   completeness=step.get("completeness", "partial_observation"),
                   association_confidence=step.get("association_confidence", "unknown"),
                   missing_stages=missing, clock_comparability="unverified",
                   optional_stage_visibility=_optional_visibility(groups, optional_observed_counts),
                   host_execute_to_output_ns=None,
                   host_execute_to_output_status="missing_or_nonunique_canonical_host_endpoint",
                   host_execute_to_output_association=step.get("output_association", "unknown"),
                   execute_to_device_end_ns=None, included_device_events=len(by_step[sid]))
        row.update(canonical_semantics(step_by_id, forward_by_id, [sid],
                                       [fid for forward in forward_rows for fid in forward["device_forward_ids"]]))
        execute = records.get(source_index(step.get("source_event_id")))
        output = records.get(source_index(step.get("output_event_id")))
        if all(r and r["domain"] == "host" and r["included_in_step_aggregates"] and r["cpu_step_ids"] == [sid]
               for r in (execute, output)):
            if execute["pid"] != output["pid"]:
                row["host_execute_to_output_status"] = "different_host_pid_clocks_unverified"
            elif output["end_ns"] < execute["end_ns"]:
                row["host_execute_to_output_status"] = "output_precedes_execute_return"
            else:
                row["host_execute_to_output_ns"] = output["end_ns"]-execute["start_ns"]
                row["host_execute_to_output_status"] = "observed_same_host_pid_associated_interval_not_certified_e2e"
        for key in (*EXPECTED[:10], "async_output_construct", *OPTIONAL_STAGES):
            metric, _ = _metrics(groups.get(key, []))
            row[key+"_busy_union_ns"] = metric["busy_union_ns"] if metric else None
        for role, name in (("main_candidate", "main"), ("draft_mtp_candidate", "dspark")):
            members = [r for r in by_step[sid] if r["role"] == role]
            metric, _ = _metrics(members)
            for key in ("start_ns", "end_ns", "duration_ns", "busy_union_ns", "uncovered_ns", "operator_sum_ns"):
                row[name+"_"+key] = metric[key] if metric else None
        model_members = [r for r in by_step[sid] if r["role"] in ("main_candidate", "draft_mtp_candidate")]
        for label, members in (("all_associated_device", by_step[sid]), ("model_forward", model_members)):
            metric, _ = _metrics(members)
            for key in ("start_ns", "end_ns", "duration_ns", "busy_union_ns", "uncovered_ns", "operator_sum_ns"):
                row[label+"_"+key] = metric[key] if metric else None
            add_span(sid+":"+label, members, [sid], sorted({fid for r in members for fid in r["device_forward_ids"]}),
                     label, label, step.get("association_confidence", "unknown"),
                     "unique_member_event_union_not_host_clipped", True)
        main_pids = {r["pid"] for r in by_step[sid] if r["role"] == "main_candidate"}
        draft_pids = {r["pid"] for r in by_step[sid] if r["role"] == "draft_mtp_candidate"}
        same_scope = len(main_pids) == 1 and main_pids == draft_pids
        main_end, draft_start = row["main_end_ns"], row["dspark_start_ns"]
        signed_gap = draft_start-main_end if same_scope and main_end is not None and draft_start is not None else None
        row["main_to_dspark_signed_gap_ns"] = signed_gap
        row["main_to_dspark_gap_ns"] = max(0, signed_gap) if signed_gap is not None else None
        row["main_dspark_span_overlap_ns"] = (max(0, min(row["main_end_ns"], row["dspark_end_ns"])-max(row["main_start_ns"], row["dspark_start_ns"]))
                                              if signed_gap is not None else None)
        row["device_pid_scopes"] = list(dict.fromkeys(r["pid"] for r in by_step[sid]))
        summary.append(row)

    for ledger in ("issues", "missing_evidence"):
        for issue in associations.get(ledger, []):
            # Preserve the canonical diagnostic record, including resolved issues.
            diagnostics.append(dict(issue, ledger=ledger))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema_version=1, association_schema_version=1, rank_id=rank,
                    association_trace_digest=associations.get("trace_digest"), origin_ns=origin,
                    origin_definition="minimum timestamp in entire input trace, before filtering; display only",
                    units=dict(original="integer ns", trace="microseconds rebased from integer ns", html="relative ms"),
                    clocks="unverified", clock_warning=CLOCK_WARNING, phase_policy="canonical phase preserved, no report-level Decode inference",
                    runtime_source_confirmation=runtime_confirmation_summary(associations),
                    runtime_evidence=associations.get("runtime_evidence"),
                    runtime_phase_warning=RUNTIME_PHASE_WARNING if any(row["phase"] == "decode_path" for row in summary) else "",
                    scope="single association artifact/rank only; PID/thread/stream scopes preserved",
                    device_clock_scope_policy="span and busy unions are per device pid; mixed-pid summary cells blank, per-pid derived spans retained",
                    selected_step_ids=[s["cpu_step_id"] for s in steps if s["cpu_step_id"] in selected],
                    source_event_count=len(events), included_source_event_count=len(records),
                    excluded_source_event_count=len(events)-len(records),
                    included_device_event_count=len(device_by_index),
                    included_host_event_count=sum(r["domain"] == "host" for r in records.values()),
                    excluded_from_step_aggregates_device_count=sum(not r["included_in_step_aggregates"] for r in device_by_index.values()),
                    source_device_event_count=len(device_indices), derived_span_count=len(derived),
                    gap_count=len(gaps), diagnostic_count=len(diagnostics), counters=dict(counts),
                    missing_stages={row["cpu_step_id"]: row["missing_stages"] for row in summary},
                    optional_stage_visibility=_optional_visibility(optional_records, optional_observed_counts),
                    optional_stage_policy="Only observed known host call names; per-step requires existing parent/thread evidence. Absent/out-of-scope is not zero and creates no event placeholder.",
                    host_execute_to_output_policy="Associated canonical output return minus execute start on the same host pid only; preserves output association quality, not certified request/device E2E latency.",
                    missing_semantics="未观测不等于未发生；不生成零耗时占位阶段；Tokenizer/Scheduler/DeTokenizer 未采集到或不在关联范围，非0",
                    flow_policy="explicit first/last device member per step/forward/pid/stream plus semantic canonical chains and validated Python ancestry; dense queue/context chains omitted",
                    source_selection="all device events in selected steps plus unassigned/conflicts; canonical host phases and evidenced named child calls; unrelated host internals omitted",
                    trace_compatibility="Chrome/Ascend Trace Event ph=X/M/s/f; portable standard JSON, MindStudio GUI import not verified",
                    artifacts=list(ARTIFACTS))
    _write_csv(directory / "timeline_stages.csv", _STAGE_FIELDS, stages)
    summary_fields = list(summary[0]) if summary else ["cpu_step_id", "phase", "missing_stages"]
    _write_csv(directory / "timeline_summary.csv", summary_fields, summary)
    _write_csv(directory / "timeline_gaps.csv", ["stage_id", "cpu_step_ids", "role", "start_ns", "end_ns", "duration_ns", "meaning"], gaps)
    _write_csv(directory / "timeline_diagnostics.csv", ["ledger", "kind", "reason", "source_event_ids", "cpu_step_ids", "device_forward_id", "device_forward_ids", "resolution"], diagnostics)
    _export(directory, records, derived, relation_specs, events, origin, process_names, thread_names, metadata, summary)
    (directory / "timeline_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def _export(directory, records, derived, relation_specs, events, origin, process_names, thread_names, metadata, summary):
    lanes, lane_ids = [], {}
    display_records = []

    def lane(domain, pid, tid, stream=None, kind="activity"):
        key = (domain, pid, tid, str(stream), kind)
        if key not in lane_ids:
            index = len(lanes)
            process = process_names.get(pid, str(pid))
            thread = thread_names.get((pid, tid), str(tid))
            label = (f"NPU {process} · stream {stream} · tid {tid}" if domain == "device" else
                     f"设备汇总 {process} · {kind}" if domain == "device_summary" else
                     f"主机 {process} · {thread} · pid={pid} tid={tid}")
            lane_ids[key] = index
            lanes.append(dict(id=index, domain=domain, source_pid=pid, source_tid=tid,
                              stream=stream, name=label, kind=kind, trace_pid=None, trace_tid=None))
        return lane_ids[key]

    for record in records.values():
        # Unknown/shared evidence has its own lane, not a misleading step color.
        kind = "未归属/冲突" if record["membership_status"] != "unique" else "activity"
        record["lane"] = lane(record["domain"], record["pid"], record["tid"], record["stream"], kind)
        display_records.append(record)
    for record in derived:
        record["lane"] = lane("device_summary", record["pid"], None, None, record["role"])
        display_records.append(record)
    relations = []
    for spec in relation_specs:
        source, target = spec["source"], spec["target"]
        if target not in records or (source not in records and spec["kind"] != "explicit_device_flow"):
            continue
        points = []
        for index in (source, target):
            event = events[index]
            if index in records:
                record = records[index]
                lid, start = record["lane"], record["start_ns"]
            else:
                args = event.get("args", {})
                domain = "device" if "Physic Stream Id" in args else "host"
                lid = lane(domain, event.get("pid"), event.get("tid"), args.get("Physic Stream Id"), "证据锚点")
                start = timestamp(event["ts"])
            points.append(dict(source_event_id=metadata["rank_id"]+":event:"+str(index), lane=lid, start_ns=start))
        relations.append(dict(spec, source_event_id=points[0]["source_event_id"], target_event_id=points[1]["source_event_id"],
                              source_lane=points[0]["lane"], target_lane=points[1]["lane"],
                              source_ns=points[0]["start_ns"], target_ns=points[1]["start_ns"],
                              clock_comparability="unverified", cross_clock_warning=CLOCK_WARNING))
    _write_csv(directory / "timeline_relations.csv", ["relation_id", "kind", "source_event_id", "target_event_id",
               "cpu_step_ids", "association_confidence", "evidence", "evidence_event_ids", "source_ns", "target_ns", "clock_comparability"], relations)
    metadata["included_relation_count"] = len(relations)
    metadata["omitted_relation_missing_endpoint_count"] = len(relation_specs)-len(relations)
    metadata["source_flow_anchor_count"] = len({r["source"] for r in relations if r["source"] not in records})
    metadata["included_source_identity_count_with_flow_anchors"] = len(records)+metadata["source_flow_anchor_count"]
    metadata["excluded_source_identity_count_with_flow_anchors"] = metadata["source_event_count"]-metadata["included_source_identity_count_with_flow_anchors"]

    # Synthetic integer viewer identities separate clock domains and special lanes;
    # every original identity is retained in metadata/args, including PID names.
    process_ids = {}
    for item in lanes:
        key = (item["domain"], item["source_pid"])
        if key not in process_ids:
            process_ids[key] = len(process_ids)+1
        item["trace_pid"], item["trace_tid"] = process_ids[key], item["id"]+1
    palette = ("thread_state_running", "thread_state_runnable", "thread_state_sleeping", "rail_response", "rail_animation", "rail_idle", "good", "bad", "olive", "yellow")
    colors = {sid: palette[i % len(palette)] for i, sid in enumerate(metadata["selected_step_ids"])}

    def common_args(record):
        return dict(source_event_id=record.get("source_event_id"), source_index=record.get("source_index"),
                    source_pid=record["pid"], source_tid=record.get("tid"), source_stream=record.get("stream"),
                    source_process_name=process_names.get(record["pid"]),
                    source_thread_name=thread_names.get((record["pid"], record.get("tid"))),
                    original_start_ns=str(record["start_ns"]), original_end_ns=str(record["end_ns"]),
                    original_duration_ns=str(record["duration_ns"]), origin_ns=str(origin),
                    cpu_step_ids=record["cpu_step_ids"], device_forward_ids=record.get("device_forward_ids", []),
                    phase=record.get("phase", "unknown"), phase_evidence=record.get("phase_evidence", "unknown"),
                    execution_contract=record.get("execution_contract", "unknown"), request_phase=record.get("request_phase", "unknown"),
                    role=record.get("role"), semantic_role=record.get("semantic_role", "unknown"), role_verified=record.get("role_verified", False),
                    role_verification_scope=record.get("role_verification_scope", "unknown"), role_evidence=record.get("role_evidence", "unknown"),
                    membership_status=record.get("membership_status"), included_in_step_aggregates=record.get("included_in_step_aggregates"),
                    association_confidence=record["association_confidence"], evidence=record.get("evidence"),
                    clock_comparability="unverified", cross_clock_warning=CLOCK_WARNING,
                    stage_id=record.get("stage_id"), stage=record.get("stage"),
                    busy_union_ns=record.get("busy_union_ns"), uncovered_ns=record.get("uncovered_ns"),
                    operator_sum_ns=record.get("operator_sum_ns"), task_type=record.get("task_type"),
                    model_id=record.get("model_id"), task_id=record.get("task_id"), connection_id=record.get("connection_id"),
                    source_cat=record.get("source_cat"), first_event_ids=record.get("first_event_ids"), last_event_ids=record.get("last_event_ids"))

    def trace_events():
        for (domain, pid), synthetic in process_ids.items():
            yield dict(ph="M", name="process_name", pid=synthetic, tid=0,
                       args=dict(name=f"{domain} · {process_names.get(pid, pid)} · source pid={pid}", source_pid=pid, clock_comparability="unverified"))
        for item in lanes:
            yield dict(ph="M", name="thread_name", pid=item["trace_pid"], tid=item["trace_tid"],
                       args=dict(name=item["name"]+" · "+item["kind"], source_pid=item["source_pid"], source_tid=item["source_tid"], stream=item["stream"]))
        for record in display_records:
            item = lanes[record["lane"]]
            owners = record["cpu_step_ids"]
            yield dict(ph="X", cat=record["kind"], name=record["name"], pid=item["trace_pid"], tid=item["trace_tid"],
                       ts=(record["start_ns"]-origin)/1000, dur=record["duration_ns"]/1000,
                       cname=colors.get(owners[0], "grey") if len(owners) == 1 and record.get("included_in_step_aggregates") else "grey",
                       args=common_args(record))
        for number, relation in enumerate(relations):
            for phase, side in (("s", "source"), ("f", "target")):
                item = lanes[relation[side+"_lane"]]
                original = relation[side+"_ns"]
                event = dict(ph=phase, cat="association", name=relation["kind"], id="timeline:"+str(number),
                             pid=item["trace_pid"], tid=item["trace_tid"], ts=(original-origin)/1000,
                             args=dict(relation_id=relation["relation_id"], source_event_id=relation["source_event_id"],
                                       target_event_id=relation["target_event_id"], original_timestamp_ns=str(original), origin_ns=str(origin),
                                       association_confidence=relation["association_confidence"], evidence=relation["evidence"],
                                       evidence_event_ids=relation.get("evidence_event_ids", []), cpu_step_ids=relation["cpu_step_ids"],
                                       source_pid=item["source_pid"], source_tid=item["source_tid"], source_stream=item["stream"],
                                       clock_comparability="unverified", cross_clock_warning=CLOCK_WARNING))
                if phase == "f":
                    event["bp"] = "e"
                yield event

    metadata["trace_event_count"] = len(process_ids)+len(lanes)+len(display_records)+2*len(relations)
    trace_count = 0
    # Insight 8.3 corrupts non-ASCII even after JSON unescaping; protect values too.
    metadata["trace_text_policy"] = "ascii_parsed_strings; generated labels English; other Unicode literal backslash escapes; HTML/CSV retain original text"
    with (directory / "timeline_trace.json").open("w", encoding="ascii") as handle:
        handle.write('{"displayTimeUnit":"ms","traceEvents":[')
        for event in trace_events():
            if trace_count:
                handle.write(",")
            handle.write(_json(trace_viewer_value(event), ensure_ascii=True))
            trace_count += 1
        handle.write('],"metadata":'+_json(trace_viewer_value(metadata), ensure_ascii=True)+"}")
    metadata["trace_event_count"] = trace_count
    _render_html(directory / "timeline.html", display_records, lanes, relations, summary, metadata, origin)


def _render_html(path, records, lanes, relations, summary, metadata, origin):
    # Pack numeric arrays, never raw args. Absolute epoch ns remain decimal strings
    # in the browser; only already-rebased numbers enter JavaScript arithmetic.
    safe_summary = [{key: str(value) if value is not None and key.endswith(("start_ns", "end_ns")) else value
                     for key, value in row.items()} for row in summary]
    data = dict(metadata=dict(metadata, origin_ns=str(origin)), lanes=lanes, steps=safe_summary, records=[], relations=[])
    for record in records:
        data["records"].append(dict(
            id=record.get("source_event_id", record.get("stage_id")), name=record["name"], lane=record["lane"],
            label=LABELS.get(record["stage"], record["name"]),
            start=(record["start_ns"]-origin)/1000, end=(record["end_ns"]-origin)/1000,
            original_start_ns=str(record["start_ns"]), original_end_ns=str(record["end_ns"]),
            duration_ns=str(record["duration_ns"]), steps=record["cpu_step_ids"], kind=record["kind"], stage=record["stage"],
            role=record.get("role"), semantic_role=record.get("semantic_role", "unknown"), role_verified=record.get("role_verified", False),
            role_verification_scope=record.get("role_verification_scope", "unknown"), role_evidence=record.get("role_evidence", "unknown"),
            phase=record.get("phase", "unknown"), phase_evidence=record.get("phase_evidence", "unknown"),
            execution_contract=record.get("execution_contract", "unknown"), request_phase=record.get("request_phase", "unknown"),
            quality=record["association_confidence"],
            evidence=record.get("evidence"), source_pid=record["pid"], source_tid=record.get("tid"), stream=record.get("stream"),
            forward_ids=record.get("device_forward_ids", []), included=record.get("included_in_step_aggregates", False),
            busy_union_ns=record.get("busy_union_ns"), uncovered_ns=record.get("uncovered_ns"),
            operator_sum_ns=record.get("operator_sum_ns"), event_count=record.get("event_count"),
            segments=[[(a-origin)/1000, (b-origin)/1000] for a, b in record.get("segments", [])]))
    for relation in relations:
        data["relations"].append(dict(id=relation["relation_id"], kind=relation["kind"],
            source_lane=relation["source_lane"], target_lane=relation["target_lane"],
            start=(relation["source_ns"]-origin)/1000, end=(relation["target_ns"]-origin)/1000,
            steps=relation["cpu_step_ids"], inferred="inferred" in relation["association_confidence"],
            quality=relation["association_confidence"], evidence=relation["evidence"],
            source=relation["source_event_id"], target=relation["target_event_id"]))
    embedded = _json(data).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    path.write_text(_HTML.replace("__TITLE__", html.escape("统一 Step 时间线 · "+metadata["rank_id"]))
                   .replace("__RUNTIME_PHASE_NOTE__", html.escape(metadata.get("runtime_phase_warning", "")) + "。" if metadata.get("runtime_phase_warning") else "")
                   .replace("__DATA__", embedded), encoding="utf-8")


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><style>
body{font:14px system-ui,sans-serif;margin:18px;background:#f5f7fa;color:#182335}h1{font-size:23px;margin:8px 0}.note{background:#fff4d4;padding:10px;border-left:4px solid #d49513;line-height:1.65}button,select,input{margin:4px;padding:6px}#toolbar{position:sticky;top:0;background:#f5f7fa;z-index:2;padding:8px 0}#viewport{height:64vh;min-height:300px;overflow:auto;border:1px solid #bcc8d6;background:white;position:relative}#spacer{position:relative}canvas{position:sticky;left:0;top:0;display:block}#tooltip{display:none;position:fixed;pointer-events:none;z-index:5;max-width:550px;background:#152338;color:white;padding:10px;white-space:pre-wrap;font:12px monospace;border-radius:5px}#details{white-space:pre-wrap;overflow:auto;max-height:280px;background:white;padding:12px}.legend{line-height:1.8}a{color:#1759a4}.badge{display:inline-block;margin-right:12px}#status{font-variant-numeric:tabular-nums}summary{cursor:pointer}#stepInfo{white-space:pre-wrap;line-height:1.6}
</style><style>#stageCards{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.stage-card{padding:8px 12px;border:1px solid #c2cddd;border-left:4px solid #166ac4;border-radius:4px;background:white;font-size:15px;font-weight:600}.stage-card small{display:block;font-size:12px;font-weight:400;color:#46566a}</style></head><body><h1>__TITLE__</h1>
<div class="note">当前展示单个 rank 的关联记录；phase 沿用 canonical 值，缺少证据时为 unknown。__RUNTIME_PHASE_NOTE__主机调用与设备 FORWARD 分列。设备侧执行耗时按边界计算，设备活动时间取事件并集，算子累计执行时间累加各算子耗时；设备事件保留 CPU 返回之后的执行部分。<br>主机/NPU 时钟尚未校准，共用原点仅供显示；箭头表示关联，跨时钟延迟未测量。缺失阶段保留缺口。JSON 使用标准 Trace Event 格式，MindStudio GUI 导入未验证。</div>
<div id="toolbar"><label>Step <select id="step"><option value="all">全部 canonical steps</option><option value="unassigned">仅未归属/冲突</option></select></label>
<button id="fit">适配</button><button id="zoomIn">放大 ×2</button><button id="zoomOut">缩小 ÷2</button>
<label><input type="checkbox" id="arrows" checked>关联箭头</label><label><input type="checkbox" id="unknown" checked>保留未归属/冲突</label>
<a href="timeline_trace.json" download>Trace Event JSON</a> · <a href="timeline_stages.csv" download>阶段 CSV</a> · <a href="timeline_summary.csv" download>Step 汇总</a> · <a href="timeline_diagnostics.csv" download>诊断</a>
<div class="legend"><span class="badge">■ 实心：实际 host 调用 / 设备事件，颜色＝Step</span><span class="badge">□ 浅色框＋内部色块：FORWARD 执行区间＋活动区间并集（空白＝所选成员未观测活动）</span><span class="badge">灰色：未归属/冲突</span><span class="badge">虚线：推定关联</span>悬停看原始名称和 ns；点击固定详情。滚动查看泳道，放大后水平滚动。</div><div id="status"></div></div>
<div id="stageCards" aria-label="所选 Step 的实测阶段耗时"></div><div id="viewport"><div id="spacer"><canvas id="canvas"></canvas></div></div>
<details open><summary>当前 Step 与缺失证据</summary><div id="stepInfo"></div></details><details open><summary>事件详情（原始 ns 为字符串，保留整数精度）</summary><pre id="details">点击事件查看详情。</pre></details><div id="tooltip"></div>
<script id="timeline-data" type="application/json">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('timeline-data').textContent), $=id=>document.getElementById(id);
const canvas=$('canvas'),ctx=canvas.getContext('2d'),vp=$('viewport'),spacer=$('spacer'),tip=$('tooltip');
const LABEL=350,TOP=40,ROW=24,colors=['#166ac4','#a84e04','#007f70','#9944ae','#c23f68','#718016','#6d58c4','#128091','#a05548','#4d773c'];
const colorMap=new Map(D.metadata.selected_step_ids.map((id,i)=>[id,'hsl('+((i*137.508)%360)+',62%,38%)']));
for(const step of D.steps){const o=document.createElement('option');o.value=step.cpu_step_id;o.textContent=step.cpu_step_id+' · phase='+step.phase;$('step').append(o);}
let zoom=1,shown=[],shownArrows=[],groups=[],laneY=new Map(),timeStart=0,timeEnd=1,plotWidth=1,totalHeight=1,hits=[],arrowHits=[],scheduled=false;
function color(r){return r.included&&r.steps.length===1?(colorMap.get(r.steps[0])||'#808995'):'#87929f';}
function keep(r){const sid=$('step').value;const loose=!r.included||r.steps.length!==1;if(sid==='unassigned')return loose;return(sid==='all'||r.steps.includes(sid))&&(!loose||$('unknown').checked)||loose&&$('unknown').checked;}
function stageCards(sid){const node=$('stageCards');node.textContent='';const s=D.steps.find(row=>row.cpu_step_id===sid);if(!s)return;const fields=[['execute_busy_union_ns','主机 execute'],['sample_busy_union_ns','主机 sample'],['output_busy_union_ns','主机 output'],['prepare_inputs_busy_union_ns','输入准备'],['attention_metadata_busy_union_ns','注意力 metadata'],['compute_logits_busy_union_ns','compute_logits'],['sampler_busy_union_ns','Sampler'],['rejection_busy_union_ns','Rejection'],['propose_busy_union_ns','Propose'],['async_copy_busy_union_ns','异步拷贝主机调用'],['main_duration_ns','main 候选 FORWARD 设备侧执行耗时'],['dspark_duration_ns','DSpark 候选 FORWARD 设备侧执行耗时'],['model_forward_duration_ns','模型 FORWARD 设备侧执行耗时'],['model_forward_busy_union_ns','模型设备活动时间'],['main_to_dspark_gap_ns','main→DSpark 间隔']];for(const [key,label]of fields){const card=document.createElement('div');card.className='stage-card';card.textContent=label+'：'+(s[key]==null?'未测量，非0':(s[key]/1e6).toFixed(3)+' ms');node.append(card);}}
function update(){const sid=$('step').value,single=sid!=='all'&&sid!=='unassigned';stageCards(sid);let candidates=D.records.filter(keep),fitRecords=single?D.records.filter(r=>r.included&&r.steps.length===1&&r.steps[0]===sid):candidates;
let a=Infinity,b=-Infinity;for(const r of fitRecords){a=Math.min(a,r.start);b=Math.max(b,r.end);}const valid=Number.isFinite(a),margin=single&&valid?Math.max(.001,(b-a)*.03):0;timeStart=valid?a-margin:0;timeEnd=valid?Math.max(a+.001,b)+margin:1;
shown=single?candidates.filter(r=>r.end>=timeStart&&r.start<=timeEnd):candidates;
shownArrows=D.relations.filter(r=>(single?r.steps.includes(sid):sid==='all'||r.steps.length!==1)&&r.start>=timeStart&&r.start<=timeEnd&&r.end>=timeStart&&r.end<=timeEnd);
const grouped=new Map();for(const r of shown){if(!grouped.has(r.lane))grouped.set(r.lane,[]);grouped.get(r.lane).push(r);}for(const r of shownArrows)for(const lid of [r.source_lane,r.target_lane])if(!grouped.has(lid))grouped.set(lid,[]);
groups=[...grouped].map(([id,records])=>({id,records,lane:D.lanes[id]}));const order={device_summary:0,host:1,device:2},summaryOrder={main_candidate:0,draft_mtp_candidate:1,model_forward:2,all_associated_device:3,graph_unknown:4};groups.sort((a,b)=>order[a.lane.domain]-order[b.lane.domain]||(summaryOrder[a.lane.kind]??5)-(summaryOrder[b.lane.kind]??5)||a.lane.name.localeCompare(b.lane.name));
laneY=new Map();let y=TOP;for(const g of groups){g.records.sort((a,b)=>a.start-b.start||b.end-a.end);let ends=[];for(const r of g.records){let depth=ends.findIndex(end=>end<=r.start);if(depth<0)depth=ends.length;ends[depth]=r.end;r.depth=depth;}g.depth=Math.max(1,ends.length);g.y=y;g.height=g.depth*ROW+12;laneY.set(g.id,y+ROW/2);y+=g.height;}totalHeight=y+20;
const selected=D.steps.filter(s=>sid==='all'||s.cpu_step_id===sid);function optionalText(stages){return Object.values(stages||{}).map(s=>s.label+'：'+s.message+(s.associated_event_count?'（关联事件 '+s.associated_event_count+'）':'')).join('；');}$('stepInfo').textContent='可选全流程阶段：'+optionalText(D.metadata.optional_stage_visibility)+'\n'+(selected.length?selected.map(s=>s.cpu_step_id+' · phase='+s.phase+' · '+s.completeness+'\n已建模阶段缺失/未观测：'+(s.missing_stages.join(', ')||'已建模阶段均有观测；不代表全流程齐全')+'\n可选阶段：'+optionalText(s.optional_stage_visibility)+'\n主机 execute→关联 output 返回：'+(s.host_execute_to_output_ns==null?'未测量（'+s.host_execute_to_output_status+'），非0':(s.host_execute_to_output_ns/1e6).toFixed(6)+' ms · '+s.host_execute_to_output_association+' · 同 pid；非已验证端到端延迟')).join('\n'):'无所选 canonical step；仅显示未归属/冲突证据。');
vp.scrollLeft=0;vp.scrollTop=0;resize();}
function resize(){const width=vp.clientWidth,height=vp.clientHeight,ratio=window.devicePixelRatio||1;canvas.width=width*ratio;canvas.height=height*ratio;canvas.style.width=width+'px';canvas.style.height=height+'px';ctx.setTransform(ratio,0,0,ratio,0,0);plotWidth=Math.max(100,width-LABEL-20)*zoom;spacer.style.width=(LABEL+plotWidth+20)+'px';spacer.style.height=Math.max(height,totalHeight)+'px';schedule();}
function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(()=>{scheduled=false;draw();});}}
function x(t){return LABEL+(t-timeStart)/(timeEnd-timeStart)*plotWidth-vp.scrollLeft;}
function draw(){const width=vp.clientWidth,height=vp.clientHeight,scroll=vp.scrollTop;ctx.clearRect(0,0,width,height);hits=[];arrowHits=[];ctx.font='12px system-ui';
for(const g of groups){let y=g.y-scroll;if(y+g.height<TOP||y>height)continue;ctx.fillStyle=g.lane.domain==='host'?'#f3f7ff':g.lane.domain==='device_summary'?'#fff8ed':'#f4faf6';ctx.fillRect(0,Math.max(TOP,y),width,g.height);ctx.strokeStyle='#d9e2eb';ctx.beginPath();ctx.moveTo(0,y+g.height);ctx.lineTo(width,y+g.height);ctx.stroke();
ctx.save();ctx.beginPath();ctx.rect(LABEL,TOP,width-LABEL,height-TOP);ctx.clip();for(const r of g.records){const left=x(r.start),right=x(r.end),yy=y+r.depth*ROW+3;if(right<LABEL||left>width||yy+18<TOP||yy>height)continue;let w=Math.max(1,right-left);ctx.fillStyle=color(r);if(r.kind==='device_span'){ctx.globalAlpha=.17;ctx.fillRect(left,yy,w,17);ctx.globalAlpha=1;ctx.strokeStyle=color(r);ctx.strokeRect(left,yy,w,17);for(const [a,b]of r.segments){ctx.fillRect(x(a),yy+10,Math.max(.7,x(b)-x(a)),6);}}else ctx.fillRect(left,yy,w,18);
if(w>60){ctx.fillStyle=r.kind==='device_span'?'#202c3c':'white';ctx.save();ctx.beginPath();ctx.rect(Math.max(LABEL,left)+3,yy,w-6,18);ctx.clip();ctx.fillText((Number(r.duration_ns)/1e6).toFixed(3)+' ms · '+(r.label||r.name),Math.max(LABEL,left)+4,yy+13);ctx.restore();}hits.push({x:Math.max(LABEL,left),y:yy,w:Math.min(width,right)-Math.max(LABEL,left),h:18,r});}ctx.restore();
ctx.fillStyle='#17263c';ctx.save();ctx.beginPath();ctx.rect(3,TOP,LABEL-8,height-TOP);ctx.clip();ctx.fillText(g.lane.name+(g.lane.kind==='activity'?'':' · '+g.lane.kind),8,Math.max(TOP+14,y+17));ctx.restore();}
let arrowCount=0;if($('arrows').checked){ctx.save();ctx.beginPath();ctx.rect(LABEL,TOP,width-LABEL,height-TOP);ctx.clip();for(const r of shownArrows){if(!laneY.has(r.source_lane)||!laneY.has(r.target_lane))continue;const a=x(r.start),b=x(r.end),ya=laneY.get(r.source_lane)-scroll,yb=laneY.get(r.target_lane)-scroll;if(a<LABEL||a>width||b<LABEL||b>width||ya<TOP||ya>height||yb<TOP||yb>height)continue;if(arrowCount>=400)break;arrowCount++;ctx.strokeStyle=r.inferred?'#a45b12':'#415773';ctx.globalAlpha=.65;ctx.setLineDash(r.inferred?[5,4]:[]);ctx.beginPath();ctx.moveTo(a,ya);ctx.bezierCurveTo(a+20,ya,b-20,yb,b,yb);ctx.stroke();ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(b-5,yb-4);ctx.lineTo(b,yb);ctx.lineTo(b-5,yb+4);ctx.stroke();arrowHits.push({x:b,y:yb,r});}ctx.restore();}
ctx.globalAlpha=1;ctx.fillStyle='#e8eef5';ctx.fillRect(0,0,width,TOP);ctx.fillStyle='#21344d';ctx.fillText('原始时钟，显示相对 ms · origin ns='+D.metadata.origin_ns,8,15);let span=(timeEnd-timeStart)/zoom;const raw=span/Math.max(2,(width-LABEL)/150),power=10**Math.floor(Math.log10(raw));const tick=[1,2,5,10].map(v=>v*power).find(v=>v>=raw)||power;const visibleStart=timeStart+vp.scrollLeft/plotWidth*(timeEnd-timeStart);for(let t=Math.ceil(visibleStart/tick)*tick;t<=timeEnd;t+=tick){const xx=x(t);if(xx>width)break;if(xx<LABEL)continue;ctx.fillText((t/1000).toFixed(3)+' ms',xx+3,32);ctx.strokeStyle='#ced8e5';ctx.beginPath();ctx.moveTo(xx,TOP);ctx.lineTo(xx,height);ctx.stroke();}
$('status').textContent='显示 '+shown.length+' 事件/执行区间，'+groups.length+' 泳道；箭头 '+arrowCount+'/'+shownArrows.length+'（仅绘制视口内最多 400 条，完整所选关联见 JSON/CSV；单 Step 未归属仅显示时间范围交集，不改变归属）。原始设备事件 '+D.metadata.source_device_event_count+'，纳入 '+D.metadata.included_device_event_count+'。';}
function hit(event){const r=canvas.getBoundingClientRect(),mx=event.clientX-r.left,my=event.clientY-r.top;for(let i=hits.length-1;i>=0;i--){const h=hits[i];if(mx>=h.x&&mx<=h.x+Math.max(2,h.w)&&my>=h.y&&my<=h.y+h.h)return h.r;}for(const h of arrowHits)if(Math.abs(mx-h.x)<7&&Math.abs(my-h.y)<7)return h.r;return null;}
canvas.addEventListener('mousemove',e=>{const r=hit(e);if(!r){tip.style.display='none';return;}tip.textContent=(r.name||r.kind)+'\n'+(r.id||'')+'\nquality='+r.quality+' · phase='+(r.phase||'unknown')+'\n'+(r.duration_ns?'观测 duration='+r.duration_ns+' ns':'关联证据：'+r.evidence);tip.style.display='block';tip.style.left=Math.min(e.clientX+15,window.innerWidth-570)+'px';tip.style.top=Math.min(e.clientY+15,window.innerHeight-150)+'px';});canvas.addEventListener('mouseleave',()=>tip.style.display='none');canvas.addEventListener('click',e=>{const r=hit(e);if(r)$('details').textContent=JSON.stringify(r,null,2)+'\n'+D.metadata.clock_warning;});
function selectFromUrl(){const location=window.location;if(!location)return;let hash=location.hash.slice(1),requested=new URLSearchParams(location.search).get('step');if(hash){try{requested=hash.startsWith('step=')?new URLSearchParams(hash).get('step'):decodeURIComponent(hash);}catch(error){requested=null;}}if(requested==='all'||requested==='unassigned'||D.metadata.selected_step_ids.includes(requested)){$('step').value=requested;zoom=1;}}
$('step').onchange=()=>{zoom=1;if(window.location)window.location.hash='step='+encodeURIComponent($('step').value);update();};$('unknown').onchange=update;$('arrows').onchange=schedule;$('fit').onclick=()=>{zoom=1;resize();};$('zoomIn').onclick=()=>{zoom=Math.min(256,zoom*2);resize();};$('zoomOut').onclick=()=>{zoom=Math.max(1,zoom/2);resize();};vp.addEventListener('scroll',schedule);window.addEventListener('resize',resize);window.addEventListener('hashchange',()=>{selectFromUrl();update();});selectFromUrl();update();
</script></body></html>'''
