"""Rank-local, evidence-preserving host/device associations for Ascend exports.

CPU intervals locate submission sites only; they never clip device membership.
Graph sequence segmentation is explicitly inferred, not a causal step mapping.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ARTIFACTS = ("step_attribution.json", "step_summary.csv", "event_associations.csv",
             "device_forwards.csv", "association_issues.csv", "flow_links.csv",
             "association_chains.csv", "missing_evidence.csv", "runtime_evidence.json")


def timestamp(value):
    return int(Decimal(str(value)) * 1000)


def bounds(event):
    start = timestamp(event["ts"])
    return start, start + timestamp(event.get("dur", 0))


def union(intervals):
    total, stop = 0, None
    for left, right in sorted(intervals):
        total += max(0, right - max(left, stop if stop is not None else left))
        stop = max(right, stop if stop is not None else right)
    return total


def _flow_key(event):
    ident = event.get("id2")
    scope = event.get("scope", "")
    if isinstance(ident, dict) and len(ident) == 1:
        if "global" in ident:
            key = ("global", ident["global"])
        elif "local" in ident:
            key = ("local", event.get("pid"), ident["local"])
        else:
            return None
    elif ident is not None:
        return None
    elif "id" in event:
        # Ascend async_npu uses trace-scoped IDs across host/device pids.
        key = ("ascend_trace", event["id"])
    else:
        return None
    return json.dumps((event.get("cat"), event.get("name"), scope, key), sort_keys=True, default=str)


def build_associations(events, rank_id="local"):
    """Build shared observed associations and auditable source-derived chains."""
    from .chains import enrich
    return enrich(_build_observed_associations(events, rank_id), events)


def _build_observed_associations(events, rank_id="local"):
    """Build directly observed associations without inferred CPU propagation."""
    prefix = str(rank_id)
    eid = lambda index: f"{prefix}:event:{index}"
    devices, executions, calls, outputs = {}, [], [], []
    flows = defaultdict(lambda: defaultdict(list))
    digest = hashlib.sha256()
    for index, event in enumerate(events):
        ph, name, args = event.get("ph"), event.get("name", ""), event.get("args", {})
        if ph in ("X", "s", "f", "t"):
            digest.update(json.dumps([index, event], sort_keys=True, default=str, separators=(",", ":")).encode())
        if ph in ("s", "f", "t") and event.get("cat") in ("async_npu", "HostToDevice"):
            key = _flow_key(event)
            flows[key][ph].append(index)
        if ph != "X":
            continue
        if "Physic Stream Id" in args:
            devices[index] = event
        elif "model_runner_v1.py(" in name and name.endswith(": execute_model"):
            executions.append(index)
        elif name.endswith(": forward") and "/deepseek_v4/dspark.py(" in name.replace("\\", "/"):
            calls.append(index)
        elif "gpu_model_runner.py(" in name and name.endswith(": get_output"):
            outputs.append(index)
    executions.sort(key=lambda i: (str(events[i]["pid"]), bounds(events[i])[0], i))
    calls.sort(key=lambda i: (bounds(events[i])[0], i))
    steps = []
    for ordinal, index in enumerate(executions):
        event = events[index]
        left, right = bounds(event)
        steps.append(dict(cpu_step_id=f"{prefix}:execute:{ordinal:03d}", source_event_id=eid(index),
                          source_index=index, pid=event["pid"], tid=event["tid"], phase="unknown",
                          execute_start_ns=left, execute_end_ns=right, execute_duration_ns=right-left,
                          output_end_ns=None, output_event_id=None, output_association="unknown_no_explicit_link"))
    by_thread = defaultdict(list)
    call_threads = defaultdict(list)
    for step in steps:
        by_thread[(step["pid"], step["tid"])].append(step)
    for index in calls:
        call_threads[(events[index]["pid"], events[index]["tid"])].append(index)

    def host_owners(event, whole=False):
        left, right = bounds(event)
        return [s["cpu_step_id"] for s in by_thread[(event["pid"], event["tid"])]
                if s["execute_start_ns"] <= left < s["execute_end_ns"]
                and (not whole or right <= s["execute_end_ns"])]

    issues, links = [], []
    direct = defaultdict(set)
    draft_members = defaultdict(set)
    targets = defaultdict(list)
    for index, event in devices.items():
        targets[(event["pid"], event["tid"], bounds(event)[0])].append(index)

    def issue(kind, indices, reason, **extra):
        issues.append(dict(kind=kind, source_event_ids=[eid(i) for i in indices], reason=reason, **extra))

    for key, phases in flows.items():
        sources, finishes = phases["s"], phases["f"]
        if key is None or len(sources) != 1 or not finishes:
            reason = "reused_or_missing_flow_source" if len(sources) != 1 else "missing_target_or_invalid_flow_identity"
            issue("unknown" if len(sources) <= 1 else "conflict", sources + finishes + phases["t"], reason, flow_key=key)
            continue
        source_index = sources[0]
        source = events[source_index]
        owners = host_owners(source)
        source_time = bounds(source)[0]
        draft_owners = [i for i in call_threads[(source["pid"], source["tid"])]
                        if bounds(events[i])[0] <= source_time < bounds(events[i])[1]]
        for target_index in finishes:
            target = events[target_index]
            candidates = [i for offset in (0, -1, 1)
                          for i in targets.get((target["pid"], target["tid"], bounds(target)[0] + offset), [])]
            if len(candidates) != 1:
                issue("unknown" if not candidates else "conflict", [source_index, target_index] + candidates,
                      "missing_or_ambiguous_device_endpoint", flow_key=key)
                continue
            device_index = candidates[0]
            direct[device_index].update(owners)
            if len(draft_owners) == 1:
                draft_members[draft_owners[0]].add(device_index)
            elif draft_owners:
                issue("conflict", [source_index, device_index] + draft_owners, "nested_forward_submission_ambiguous")
            links.append(dict(source_event_id=eid(source_index), target_event_id=eid(target_index),
                              device_event_id=eid(device_index), source_index=source_index,
                              device_index=device_index, cpu_step_ids=owners, flow_key=key,
                              evidence="explicit_flow_unique_source_endpoint", intermediate_event_ids=[eid(i) for i in phases['t']],
                              forward_call_ids=[eid(i) for i in draft_owners]))
            if len(owners) != 1:
                issue("conflict" if owners else "unknown", [source_index, device_index],
                      "submission_in_multiple_or_no_cpu_candidate", cpu_step_ids=owners)

    groups = []
    graph_keys = defaultdict(list)
    for index, event in devices.items():
        args = event.get("args", {})
        model = args.get("Model Id")
        if model is not None and str(model) not in ("4294967295", "-1") and "connection_id" in args:
            graph_keys[(event["pid"], str(model), str(args["connection_id"]))].append(index)
    for key, members in graph_keys.items():
        streams = defaultdict(list)
        for index in members:
            streams[str(devices[index]["args"]["Physic Stream Id"])].append(index)
        # Only device-side repeated task signatures delimit replay candidates.
        cycles = {}
        valid = True
        for stream, indices in streams.items():
            indices.sort(key=lambda i: (bounds(devices[i])[0], i))
            first_task = devices[indices[0]]["args"].get("Task Id")
            chunks = [[]]
            for index in indices:
                task = devices[index]["args"].get("Task Id")
                if chunks[-1] and first_task is not None and task == first_task:
                    chunks.append([])
                chunks[-1].append(index)
            signatures = [[(devices[i]["args"].get("Task Id"), devices[i]["name"]) for i in chunk] for chunk in chunks]
            if any(s != signatures[0] for s in signatures):
                valid = False
            cycles[stream] = chunks
        counts = {len(chunks) for chunks in cycles.values()}
        if not valid or len(counts) != 1:
            issue("conflict", members, "graph_reuse_or_truncation_cannot_segment", graph_key=list(key))
            groups.append(dict(member_indices=members, role="main_candidate", evidence="unresolved_graph_membership",
                               association_confidence="conflict", graph_key=list(key), source_call_index=None))
            continue
        count = next(iter(counts))
        for replay in range(count):
            selected = [i for chunks in cycles.values() for i in chunks[replay]]
            role = "main_candidate" if any(devices[i]["name"] == "HcPre" for i in selected) else "graph_unknown"
            confidence = "graph_membership" if count == 1 else "graph_sequence_inferred"
            groups.append(dict(member_indices=selected, role=role, evidence=confidence,
                               association_confidence=confidence, graph_key=list(key), source_call_index=None))
        if count > 1:
            issue("unknown", [], "replay_instances_inferred_from_equal_per_stream_task_sequences_not_explicit_replay_ids",
                  graph_key=list(key), replay_count=count)
    for index in calls:
        members = sorted(draft_members[index])
        groups.append(dict(member_indices=members, role="draft_mtp_candidate", evidence="forward_call_explicit_flows",
                           association_confidence="evidence_linked" if members else "unknown",
                           graph_key=None, source_call_index=index))
    groups.sort(key=lambda g: min((bounds(devices[i])[0] for i in g["member_indices"]), default=0))
    membership = defaultdict(list)
    for ordinal, group in enumerate(groups):
        group["device_forward_id"] = f"{prefix}:forward:{ordinal:03d}"
        group["phase"] = "unknown"
        group["role_verified"] = False
        group["completeness"] = "partial_observation"
        group["member_event_ids"] = [eid(i) for i in group["member_indices"]]
        intervals = [bounds(devices[i]) for i in group["member_indices"]]
        group.update(device_start_ns=min((a for a, b in intervals), default=None),
                     device_end_ns=max((b for a, b in intervals), default=None),
                     device_busy_ns=union(intervals), operator_sum_ns=sum(b-a for a, b in intervals))
        group["device_span_ns"] = (group["device_end_ns"]-group["device_start_ns"]) if intervals else None
        group["cpu_step_ids"] = sorted(set().union(*(direct[i] for i in group["member_indices"])))
        group["source_call_event_id"] = eid(group["source_call_index"]) if group["source_call_index"] is not None else None
        group["step_association_confidence"] = "unknown"
        if group["cpu_step_ids"]:
            group["step_association_confidence"] = "member_flows_only"
        if len(group["cpu_step_ids"]) > 1:
            issue("shared", group["member_indices"], "forward_members_link_multiple_cpu_candidates",
                  device_forward_id=group["device_forward_id"], cpu_step_ids=group["cpu_step_ids"])
        for index in group["member_indices"]:
            membership[index].append(group["device_forward_id"])

    associations = []
    step_by_id = {s["cpu_step_id"]: s for s in steps}
    for index, event in devices.items():
        owners = sorted(direct[index])
        confidence = "evidence_linked" if len(owners) == 1 else "conflict" if owners else "unknown"
        forward_ids = membership[index]
        if len(forward_ids) > 1:
            confidence = "conflict"
            issue("conflict", [index], "event_in_multiple_forward_candidates", device_forward_ids=forward_ids)
        left, right = bounds(event)
        intersects = [s["cpu_step_id"] for s in steps if left < s["execute_end_ns"] and right > s["execute_start_ns"]]
        crossed = [sid for sid in owners if left < step_by_id[sid]["execute_end_ns"] < right
                   or left >= step_by_id[sid]["execute_end_ns"]]
        row = dict(event_id=eid(index), source_index=index, name=event["name"], pid=event["pid"],
                   stream=event["args"]["Physic Stream Id"], start_ns=left, end_ns=right,
                   cpu_step_ids=owners, device_forward_ids=forward_ids, association_confidence=confidence,
                   intersecting_cpu_candidates=intersects, clock_comparability="unverified",
                   exclusion_reason="" if confidence == "evidence_linked" else "no_unique_causal_cpu_owner")
        associations.append(row)
        if crossed or (owners and set(intersects)-set(owners)):
            issue("cross_boundary", [index], "raw_timestamp_cpu_boundary_comparison_only_clocks_unverified",
                  cpu_step_ids=owners, intersecting_cpu_candidates=intersects, boundary_type="execute_return_or_other_execute")
        if len(owners) > 1:
            issue("conflict", [index], "multiple_flow_cpu_owners", cpu_step_ids=owners)
    for step in steps:
        selected = [a for a in associations if a["cpu_step_ids"] == [step["cpu_step_id"]]
                    and a["association_confidence"] == "evidence_linked"]
        intervals = [(a["start_ns"], a["end_ns"]) for a in selected]
        step.update(associated_device_busy_ns=union(intervals),
                    associated_operator_sum_ns=sum(b-a for a, b in intervals),
                    associated_device_span_ns=max(b for a, b in intervals)-min(a for a, b in intervals) if intervals else None)
        step.update(associated_device_start_ns=min((a["start_ns"] for a in selected), default=None),
                    associated_device_end_ns=max((a["end_ns"] for a in selected), default=None),
                    associated_device_count=len(selected), phase_evidence="not_available",
                    association_confidence="evidence_linked_partial" if selected else "unknown",
                    completeness="partial_observation", excluded_from_complete_latency=True,
                    exclusion_reason="trace_completeness_and_output_link_unverified",
                    execute_to_device_end_ns=None, clock_comparability="unverified")
        step["device_forward_ids"] = sorted({f for a in selected for f in a["device_forward_ids"]})
    for index in outputs:
        issue("unknown", [index], "output_has_no_verified_cpu_step_link", output_end_ns=bounds(events[index])[1])
    return dict(schema_version=1, rank_id=prefix, trace_digest=digest.hexdigest(),
                steps=steps, events=associations, forwards=groups, flow_links=links, issues=issues,
                metadata=dict(source_event_count=len(events), cpu_candidate_count=len(steps),
                              device_event_count=len(devices), device_forward_count=len(groups),
                              association_counts=dict(Counter(a["association_confidence"] for a in associations)),
                              issue_counts=dict(Counter(a["kind"] for a in issues)),
                              excluded_complete_step_count=len(steps), output_event_count=len(outputs),
                              unmodeled_event_count=len(events)-len(devices)-len(executions)-len(outputs),
                              completeness="not_certified_no_capture_completeness_metadata",
                              phase="unknown", clocks="unverified_no_cross_clock_durations",
                              graph_policy="equal per-stream repeated task sequences yield inferred replay candidates; no CPU-window clipping; no inferred graph-to-step propagation",
                              rank_alignment="none; ordinal equality is not cross-rank identity"))


def export_associations(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ARTIFACTS[0]).write_text(json.dumps(model, indent=2, default=str), encoding="utf-8")
    if "runtime_evidence" in model:
        (directory / "runtime_evidence.json").write_text(json.dumps(model["runtime_evidence"], ensure_ascii=False, indent=2), encoding="utf-8")
    for filename, key, default in ((ARTIFACTS[1], "steps", "cpu_step_id"), (ARTIFACTS[2], "events", "event_id"),
                                   (ARTIFACTS[3], "forwards", "device_forward_id"),
                                   (ARTIFACTS[4], "issues", "kind"), (ARTIFACTS[5], "flow_links", "source_event_id"),
                                   (ARTIFACTS[6], "association_chains", "chain_id"), (ARTIFACTS[7], "missing_evidence", "kind")):
        rows = model[key]
        fields = list(dict.fromkeys(k for row in rows for k in row)) or [default]
        with (directory / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def load_associations(path, events=None):
    model = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if model.get("schema_version") != 1:
        raise ValueError("Unsupported step attribution schema")
    if events is not None:
        actual = build_associations(events, model["rank_id"])
        if "runtime_evidence" in model:
            from .runtime_evidence import attach_runtime_evidence
            evidence = model["runtime_evidence"]
            attach_runtime_evidence(actual, events, evidence["runtime_root"], evidence["script"]["path"],
                                    evidence["model_config"]["path"])
        if actual != model:
            raise ValueError("Step attribution does not match trace or current association rules")
    return model


def event_fields(model, source_index):
    row = next((a for a in model["events"] if a["source_index"] == source_index), None)
    if row is None:
        return dict(cpu_step_ids="", device_forward_ids="", causal_association="unknown")
    return dict(cpu_step_ids=";".join(row["cpu_step_ids"]), device_forward_ids=";".join(row["device_forward_ids"]),
                causal_association=row["association_confidence"], source_event_id=row["event_id"])
