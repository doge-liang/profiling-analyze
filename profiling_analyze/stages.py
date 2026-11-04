import csv
import shutil
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from .io import load_trace
from .attribution import ARTIFACTS, build_associations, export_associations
from .step_statistics import canonical_semantics, runtime_confirmation_summary, validate_model


PERF_FIELDS = (
    "aicore_time(us)", "aic_total_cycles", "aic_mac_time(us)", "aic_mac_ratio",
    "aic_scalar_time(us)", "aic_scalar_ratio", "aic_mte1_time(us)", "aic_mte1_ratio",
    "aic_mte2_time(us)", "aic_mte2_ratio", "aic_mte3_time(us)", "aic_mte3_ratio",
    "aic_fixpipe_time(us)", "aic_fixpipe_ratio", "aic_icache_miss_rate",
    "aiv_time(us)", "aiv_total_cycles", "aiv_vec_time(us)", "aiv_vec_ratio",
    "aiv_scalar_time(us)", "aiv_scalar_ratio", "aiv_mte2_time(us)", "aiv_mte2_ratio",
    "aiv_mte3_time(us)", "aiv_mte3_ratio", "aiv_icache_miss_rate", "cube_utilization(%)",
)
IDENTITY_FIELDS = (
    "stream_id", "name", "input_shapes", "input_dtypes", "output_shapes",
    "output_dtypes", "input_formats", "output_formats", "accelerator_core",
    "compute_step", "step_evidence",
)


def metric_number(value):
    try:
        number = Decimal(str(value).strip())
    except ArithmeticError:
        return None
    return number if number.is_finite() else None


def resource_bound(row, core=None):
    ratios = {}
    pipelines = {
        "aic": ("mac", "scalar", "mte1", "mte2", "mte3", "fixpipe"),
        "aiv": ("vec", "scalar", "mte2", "mte3"),
    }
    for selected_core in (core,) if core else pipelines:
        for pipeline in pipelines[selected_core]:
            resource = f"{selected_core}_{pipeline}"
            value = metric_number(row.get(f"{resource}_ratio", ""))
            if value is not None and 0 <= value <= 1:
                ratios[pipeline if core else resource] = value
    peak = max(ratios.values()) if ratios else None
    if peak is None or peak == 0:
        return "Unknown", peak if peak is not None else ""
    leaders = sorted(name for name, value in ratios.items() if value == peak)
    return "bound:" + "+".join(leaders), peak


def pressure_hint(row, core):
    return resource_bound(row, core)[0]


def bound_fields(row):
    result = {}
    for core in ("aic", "aiv"):
        label, ratio = resource_bound(row, core)
        if label == "Unknown":
            accelerator = row.get("accelerator_core", row.get("Accelerator Core", ""))
            resource_name = core.upper()
            if core == "aic" and accelerator == "AI_VECTOR_CORE":
                label = "not_applicable:AIV_only"
                ratio = "N/A:AIV_only_no_AIC"
            elif accelerator == "AI_CPU":
                label = "not_applicable:AI_CPU"
                ratio = f"N/A:AI_CPU_no_{resource_name}"
            elif ratio == "":
                label = f"unknown:{resource_name}_metrics_missing_or_invalid"
                ratio = f"N/A:{resource_name}_metrics_missing_or_invalid"
            elif core == "aiv" and accelerator == "AI_CORE":
                label = "no_recorded_AIV_activity:AI_CORE"
                ratio = "0:no_recorded_AIV_activity:AI_CORE"
            else:
                label = f"unknown:{resource_name}_ratios_all_zero"
                ratio = f"0:{resource_name}_ratios_all_zero"
        result[f"{core}_pressure_hint"] = label
        result[f"{core}_bound_ratio"] = ratio
    result["bound_type"], result["bound_ratio"] = resource_bound(row)
    return result


def performance_summary(rows):
    result = {}
    accelerators = {row.get("accelerator_core", row.get("Accelerator Core", "")) for row in rows}
    means = {"accelerator_core": next(iter(accelerators)) if len(accelerators) == 1 else ""}
    for field in PERF_FIELDS:
        values = [number for row in rows
                  if (number := metric_number(row.get(field, ""))) is not None
                  and number >= 0
                  and (not field.endswith("_ratio") or number <= 1)
                  and (field != "cube_utilization(%)" or number <= 100)]
        mean = round(sum(values) / len(values), 6) if values else ""
        result[f"{field}_mean"] = mean
        result[f"{field}_max"] = max(values) if values else ""
        result[f"{field}_valid_count"] = len(values)
        means[field] = mean
    result.update(bound_fields(means))
    return result


def parse_shapes(value):
    try:
        return [tuple(int(size.strip()) for size in shape.split(",")) if shape.strip() else ()
                for shape in value.strip().strip('"').split(";")]
    except ValueError:
        return []


def compute_step(kernel, phase, config, model):
    inputs = parse_shapes(kernel.get("Input Shapes", ""))
    outputs = parse_shapes(kernel.get("Output Shapes", ""))
    if model != "main" or not inputs or not outputs or not inputs[0] or not outputs[0]:
        return "unresolved", "insufficient_shape_or_model_evidence"
    name = kernel["Name"]
    input_width, output_width = inputs[0][-1], outputs[0][-1]
    hidden = config.get("hidden_size")
    intermediate = config.get("moe_intermediate_size")
    query_rank = config.get("q_lora_rank")
    heads, head_dim = config.get("num_attention_heads"), config.get("head_dim")
    index_heads, index_dim = config.get("index_n_heads"), config.get("index_head_dim")
    output_groups, output_rank = config.get("o_groups"), config.get("o_lora_rank")
    step = "unresolved"
    if "Matmul" in name or "MatMul" in name:
        if phase == "attention":
            signatures = [
                (hidden, query_rank, "attention.q_a_proj"),
                (query_rank, heads * head_dim if heads and head_dim else None, "attention.q_b_proj"),
                (hidden, head_dim, "attention.kv_proj"),
                (query_rank, index_heads * index_dim if index_heads and index_dim else None, "attention.indexer.query_proj"),
                (hidden, index_heads, "attention.indexer.weights_proj"),
                (output_groups * output_rank if output_groups and output_rank else None, hidden, "attention.o_b_proj"),
            ]
            matches = [label for left, right, label in signatures
                       if left is not None and right is not None and (input_width, output_width) == (left, right)]
            if len(matches) == 1:
                step = matches[0]
            if "TransposeQuantBatchMatMul" in name and output_width == output_rank:
                step = "attention.o_a_proj"
        elif phase == "moe":
            branch = "routed_experts" if "GroupedMatmul" in name else "shared_experts"
            shared_count = config.get("n_shared_experts", 1)
            width = intermediate if branch == "routed_experts" else intermediate * shared_count if intermediate else None
            if width and (input_width, output_width) == (hidden, 2 * width):
                step = f"moe.{branch}.gate_up_proj"
            elif width and (input_width, output_width) == (width, hidden):
                step = f"moe.{branch}.down_proj"
            elif (input_width, output_width) == (hidden, config.get("n_routed_experts")):
                step = "moe.router"
    elif name == "SwigluGroupQuant" and phase == "moe" and input_width == 2 * output_width:
        step = "moe.swiglu_quant"
    elif name in ("MoeDistributeDispatchV3", "MoeDistributeCombineV3") and phase == "moe":
        step = "moe.dispatch" if name == "MoeDistributeDispatchV3" else "moe.combine"
    return step, "config_shape_heuristic" if step != "unresolved" else "shape_signature_only"


def ns(value):
    number = Decimal(str(value).strip())
    require(number.is_finite(), "Timestamp/duration must be finite")
    return int(number * 1000)


def us(value):
    return round(value / 1000, 6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configured_layers(config):
    layer_count = config["num_hidden_layers"]
    require(type(layer_count) is int and layer_count > 0, "Invalid num_hidden_layers")
    ratios = config.get("compress_ratios")
    require(
        isinstance(ratios, list) and len(ratios) >= layer_count,
        "Explicit compress_ratios required for every main layer",
    )
    types = {0: "SWA", 4: "CSA", 128: "HCA"}
    result = []
    for layer_id, ratio in enumerate(ratios[:layer_count]):
        require(
            type(ratio) is int and ratio in types,
            f"Unsupported compression ratio for layer {layer_id}: {ratio}",
        )
        result.append(
            {
                "model": "main",
                "layer_id": layer_id,
                "display_layer_number": layer_id + 1,
                "compress_ratio": ratio,
                "layer_type": types[ratio],
                "classification_source": "config.compress_ratios",
                "layer_id_basis": "device_execution_order_mapped_to_config",
            }
        )
    return result


def read_kernels(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Name", "Stream ID", "Task ID", "Start Time(us)", "Duration(us)"}
        require(required <= set(reader.fieldnames or []), f"{path}: missing kernel columns {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    require(rows, f"{path}: no kernels")
    for index, row in enumerate(rows):
        row["uid"] = index
        row["start"] = ns(row["Start Time(us)"])
        row["duration"] = ns(row["Duration(us)"])
        require(Decimal(row["Duration(us)"]) >= 0, f"{path}: row {index + 2}: negative duration")
        row["end"] = row["start"] + row["duration"]
    return sorted(rows, key=lambda row: row["start"])


def pairs(kernels):
    result = []
    opened = None
    for kernel in sorted(kernels, key=lambda row: row["start"]):
        if kernel["Name"] == "HcPre":
            require(opened is None, "Nested HcPre: stage boundary assumption failed")
            opened = kernel
        elif kernel["Name"] == "HcPost":
            require(opened is not None, "HcPost without HcPre")
            result.append((opened["start"], kernel["end"]))
            opened = None
    require(opened is None, "Unclosed HcPre")
    return result


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stage_members(group, left, right):
    return [kernel for kernel in group if kernel["start"] < right and kernel["end"] > left]


def interval_union_ns(intervals):
    total = 0
    end = None
    for left, right in sorted(intervals):
        if end is None or left > end:
            total += right - left
        elif right > end:
            total += right - end
        end = right if end is None else max(end, right)
    return total


def copy_purpose(stack):
    rules = (
        ("commit_block_table", "kv_block_table"),
        ("_copy_valid_sampled_token_count", "valid_sampled_token_count"),
        ("_copy_draft_token_ids_to_cpu", "draft_token_ids"),
        ("_calc_spec_decode_metadata", "spec_decode_metadata"),
        ("_prepare_input_ids", "input_ids_preparation"),
        ("_pad_query_start_loc_for_fia", "query_start_loc_padding"),
        ("get_cos_and_sin_dsa", "rope_cos_sin"),
        ("_build_sas_metadata", "attention_sas_metadata"),
        ("_build_qli_metadata", "attention_qli_metadata"),
        ("build_req_metadata_for_drafting", "draft_request_metadata"),
        ("build_for_drafting", "draft_attention_metadata"),
        ("build_req_metadata", "attention_request_metadata"),
        ("update_num_computed_tokens_for_batch_change", "computed_token_counts"),
        ("prepare_next_token_ids_padded", "draft_next_token_preparation"),
    )
    for function, purpose in rules:
        if any(name.endswith(": " + function) for name in stack):
            return purpose
    if any("gpu_model_runner.py(" in name and name.endswith(": __init__") for name in stack):
        return "async_output_buffers"
    if any("dsa_v1.py(" in name and name.endswith(": build") for name in stack):
        return "attention_metadata_other"
    if any(name.endswith(": _prepare_inputs") for name in stack):
        return "input_buffers_unresolved"
    if any(name.endswith(": _propose") for name in stack):
        return "draft_buffers_unresolved"
    return "unresolved"


def export_data_copies(events, directory, origin, *, associations=None):
    unified = associations is not None
    associations = build_associations(events) if associations is None else associations
    export_associations(associations, directory)
    source_indices, device_by_index = {}, {}
    step_by_source = {row["source_index"]: row["cpu_step_id"] for row in associations["steps"]}
    causal_by_source = {row["source_index"]: row for row in associations["events"]}
    phase_names = ("_prepare_inputs", "_build_attention_metadata")
    copy_names = ("acl_memcpy_host_to_device", "aclnnInplaceCopy")
    spans = defaultdict(list)
    hosts = defaultdict(list)
    enqueues = defaultdict(list)
    dequeues = defaultdict(list)
    apis = defaultdict(list)
    devices = defaultdict(list)
    executions = []
    phases = []

    def bounds(event):
        start = ns(event["ts"])
        return start, start + ns(event["dur"])

    def contains(parent, child):
        left, right = bounds(parent)
        start, end = bounds(child)
        return left <= start and end <= right

    for source_index, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        source_indices[id(event)] = source_index
        name = event.get("name", "")
        thread = (event["pid"], event["tid"])
        if event.get("cat") in ("python_function", "cpu_op"):
            spans[thread].append(event)
        if "model_runner_v1.py(" in name:
            if name.endswith(": execute_model"):
                executions.append(event)
            elif any(name.endswith(": " + phase) for phase in phase_names):
                phases.append(event)
        if name in copy_names and event.get("cat") == "cpu_op":
            hosts[thread].append(event)
        elif name in tuple("Enqueue@" + copy_name for copy_name in copy_names):
            enqueues[thread].append(event)
        elif name in tuple("Dequeue@" + copy_name for copy_name in copy_names):
            dequeues[(event["pid"], event.get("args", {}).get("correlation_id"))].append(event)
        elif name == "AscendCL@aclrtMemcpyAsync":
            apis[event.get("args", {}).get("connection_id")].append(event)
        if "Physic Stream Id" in event.get("args", {}):
            device_by_index[source_index] = event
            devices[(event["pid"], event["tid"], ns(event["ts"]))].append(event)
    executions.sort(key=lambda event: (event["pid"], event["tid"], ns(event["ts"])))
    phase_records = []
    for phase in sorted(phases, key=lambda event: ns(event["ts"])):
        owners = [index for index, execution in enumerate(executions)
                  if (execution["pid"], execution["tid"]) == (phase["pid"], phase["tid"])
                  and contains(execution, phase)]
        if len(owners) == 1:
            execution_id = step_by_source[source_indices[id(executions[owners[0]])]] if unified else f"execute_{owners[0]:03d}"
            phase_records.append((phase, execution_id, phase["name"].rsplit(": ", 1)[-1]))
    device_links = defaultdict(list)
    for link in associations["flow_links"]:
        source = events[link["source_index"]]
        if source.get("cat") != "async_npu" or source.get("name") != "torch_to_npu":
            continue
        device = device_by_index[link["device_index"]]
        device_links[(source["pid"], source["tid"])].append((ns(source["ts"]), device, source.get("id", link["flow_key"])))
    rows = []
    row_devices = {}
    device_owners = {}
    phase_other_copies = Counter()
    purpose_ordinals = Counter()
    data_candidates = {
        "kv_block_table": "block_table buffers; individual KV group identity not recorded",
        "input_ids_preparation": "async branch: sampled_tokens_index_tensor; prev_common_req_indices_tensor; draft_tokens_index_tensor; prev_draft_token_indices_tensor; other branches may upload input_ids",
        "spec_decode_metadata": "cu_num_draft_tokens; cu_num_sampled_tokens; logits_indices; target_logits_indices; bonus_logits_indices",
        "input_buffers_unresolved": "candidates: prev_positions; query_start_loc; discard_request_indices/mask; computed_token_tensor_cpu; prev_num_draft_tokens; req_indices; query_pos; num_scheduled_tokens; num_decode_draft_tokens; branch-dependent",
    }
    for thread, thread_hosts in hosts.items():
        ordered = sorted(spans[thread], key=lambda event: ns(event["ts"]))
        cursor = 0
        active = []
        for host in sorted(thread_hosts, key=lambda event: ns(event["ts"])):
            start, end = bounds(host)
            matching_phases = [(phase, execution_id, phase_name) for phase, execution_id, phase_name in phase_records
                               if (phase["pid"], phase["tid"]) == thread and contains(phase, host)]
            if not matching_phases:
                continue
            phase, execution_id, phase_name = min(matching_phases, key=lambda record: ns(record[0]["dur"]))
            while cursor < len(ordered) and ns(ordered[cursor]["ts"]) <= start:
                active.append(ordered[cursor])
                cursor += 1
            active = [event for event in active if bounds(event)[1] > start]
            parents = sorted((event for event in active if contains(event, host)), key=lambda event: ns(event["dur"]))
            stack = [event["name"] for event in parents if event.get("cat") == "python_function" and ".py(" in event["name"]]
            signatures = [{field: value for field, value in event.get("args", {}).items()
                           if "shape" in field.lower() or "type" in field.lower()}
                          for event in parents if event.get("cat") == "cpu_op"]
            signature = next((signature for signature in signatures if signature), {})
            links = [(device, flow_id) for timestamp, device, flow_id in device_links[thread] if start <= timestamp < end]
            linked = {id(device): device for device, _ in links}
            enqueue_matches = [event for event in enqueues[thread]
                               if event["name"] == "Enqueue@" + host["name"] and contains(host, event)]
            enqueue = enqueue_matches[0] if len(enqueue_matches) == 1 else None
            correlation = enqueue.get("args", {}).get("correlation_id") if enqueue else None
            dequeue_matches = [event for event in dequeues.get((thread[0], correlation), [])
                               if event["name"] == "Dequeue@" + host["name"]] if correlation is not None else []
            dequeue = dequeue_matches[0] if len(dequeue_matches) == 1 else None
            api_matches = []
            noncausal = any(bounds(device)[0] < start for device in linked.values())
            for device in linked.values():
                connection = device.get("args", {}).get("connection_id")
                candidates = [event for event in apis.get(connection, [])
                              if connection is not None and dequeue is not None
                              and event["tid"] == dequeue["tid"] and contains(dequeue, event)]
                if len(candidates) == 1:
                    api_matches.append(candidates[0])
                    noncausal |= bounds(device)[0] < bounds(candidates[0])[0]
            unique_apis = {id(event): event for event in api_matches}
            complete = bool(linked) and enqueue is not None and dequeue is not None and len(api_matches) == len(linked)
            copy_id = len(rows)
            purpose = copy_purpose(stack)
            ordinal_key = (execution_id, phase_name, ns(phase["ts"]), purpose, host["name"])
            purpose_ordinals[ordinal_key] += 1
            for device_id in linked:
                require(device_id not in device_owners, "Device task linked to multiple preparation copy calls")
                device_owners[device_id] = copy_id
            row_devices[copy_id] = list(linked.values())
            intervals = [bounds(event) for event in linked.values()]
            row = {
                "copy_id": copy_id, "execution_id": execution_id, "phase": phase_name,
                "host_op": host["name"],
                "copy_kind": "H2D" if host["name"] == "acl_memcpy_host_to_device" else "D2D",
                "direction": "H2D" if host["name"] == "acl_memcpy_host_to_device" else "D2D",
                "direction_evidence": "host_operator_semantics; not per-address verification",
                "phase_start_us": us(ns(phase["ts"]) - origin), "purpose": purpose,
                "purpose_copy_ordinal": purpose_ordinals[ordinal_key],
                "source_data_candidates": data_candidates.get(purpose, "unresolved"),
                "tensor_identity_evidence": "enclosing_function_only; exact buffer unresolved unless function-specific",
                "host_pid": thread[0], "host_tid": thread[1], "host_start_us": us(start - origin),
                "host_end_us": us(end - origin), "host_duration_us": us(end - start),
                "tensor_signature": json.dumps(signature, sort_keys=True, default=str),
                "device_link_status": "linked" if linked else "missing_or_ambiguous",
                "flow_ids": ";".join(str(flow_id) for _, flow_id in links),
                "chain_status": "complete" if complete else "incomplete",
                "correlation_id": correlation if correlation is not None else "",
                "dequeue_tid": dequeue["tid"] if dequeue else "",
                "enqueue_start_us": us(ns(enqueue["ts"]) - origin) if enqueue else "",
                "enqueue_duration_us": us(ns(enqueue["dur"])) if enqueue else "",
                "dequeue_start_us": us(ns(dequeue["ts"]) - origin) if dequeue else "",
                "dequeue_duration_us": us(ns(dequeue["dur"])) if dequeue else "",
                "enqueue_to_dequeue_start_us": us(ns(dequeue["ts"]) - ns(enqueue["ts"])) if enqueue and dequeue else "",
                "enqueue_end_to_dequeue_start_us": us(ns(dequeue["ts"]) - bounds(enqueue)[1]) if enqueue and dequeue else "",
                "api_count": len(unique_apis),
                "api_start_us": us(min(ns(event["ts"]) for event in unique_apis.values()) - origin) if unique_apis else "",
                "api_end_us": us(max(bounds(event)[1] for event in unique_apis.values()) - origin) if unique_apis else "",
                "api_duration_sum_us": us(sum(ns(event["dur"]) for event in unique_apis.values())) if unique_apis else "",
                "device_count": len(linked),
                "device_names": ";".join(event["name"] for event in linked.values()),
                "device_memcpy_count": sum("MEMCPY" in event["name"].upper() for event in linked.values()),
                "device_non_memcpy_count": sum("MEMCPY" not in event["name"].upper() for event in linked.values()),
                "connection_ids": ";".join(str(event.get("args", {}).get("connection_id", "")) for event in linked.values()),
                "device_tasks": ";".join(f"{event['pid']}:{event['tid']}:{event.get('args', {}).get('Task Id', '')}" for event in linked.values()),
                "device_start_us": us(min(left for left, _ in intervals) - origin) if intervals else "",
                "device_end_us": us(max(right for _, right in intervals) - origin) if intervals else "",
                "device_duration_sum_us": us(sum(right - left for left, right in intervals)) if intervals else "",
                "cross_clock_status": "noncausal_timestamps" if noncausal else ("no_detected_order_violation" if intervals else "missing_device"),
                "host_to_device_complete_raw_us": us(max(right for _, right in intervals) - start) if intervals else "",
                "host_to_device_complete_us": us(max(right for _, right in intervals) - start) if intervals and not noncausal else "",
            }
            causal = [causal_by_source[source_indices[id(device)]] for device in linked.values()]
            row.update(source_event_id=f"{associations['rank_id']}:event:{source_indices[id(host)]}",
                       cpu_step_ids=";".join(sorted({s for a in causal for s in a["cpu_step_ids"]})),
                       device_forward_ids=";".join(sorted({f for a in causal for f in a["device_forward_ids"]})),
                       device_source_event_ids=";".join(a["event_id"] for a in causal),
                       causal_association=("evidence_linked" if causal and all(a["association_confidence"] == "evidence_linked" for a in causal)
                                           else "inferred" if causal and all(a["association_confidence"] in ("evidence_linked", "inferred") for a in causal)
                                           else "unknown_or_conflict"),
                       clock_comparability="unverified",
                       timing_mode="unified_no_cross_clock_durations" if unified else "legacy_raw_cross_clock_differences_not_latency")
            rows.append(row)
    phase_rows = []
    for phase, execution_id, phase_name in phase_records:
        selected = [row for row in rows if row["execution_id"] == execution_id and row["phase"] == phase_name
                    and row["phase_start_us"] == us(ns(phase["ts"]) - origin)]
        linked_devices = [event for row in selected for event in row_devices[row["copy_id"]]]
        intervals = [bounds(event) for event in linked_devices]
        all_linked = all(row["device_link_status"] == "linked" for row in selected)
        anomaly_count = sum(row["cross_clock_status"] == "noncausal_timestamps" for row in selected)
        left, right = bounds(phase)
        other_count = sum(event.get("name") == "aclnnInplaceCopy" and contains(phase, event)
                          for event in spans[(phase["pid"], phase["tid"])])
        phase_other_copies[phase_name] += other_count
        phase_rows.append({
            "execution_id": execution_id, "phase": phase_name, "host_pid": phase["pid"], "host_tid": phase["tid"],
            "phase_start_us": us(left - origin), "phase_end_us": us(right - origin), "phase_cpu_wall_us": us(right - left),
            "copy_count": len(selected), "linked_copy_count": sum(row["device_link_status"] == "linked" for row in selected),
            "h2d_count": sum(row["copy_kind"] == "H2D" for row in selected),
            "d2d_count": sum(row["copy_kind"] == "D2D" for row in selected),
            "complete_chain_count": sum(row["chain_status"] == "complete" for row in selected),
            "inplace_copy_cpu_count": other_count,
            "cross_clock_anomaly_count": anomaly_count,
            "host_duration_sum_us": round(sum(row["host_duration_us"] for row in selected), 6),
            "device_count": len(intervals), "device_duration_sum_us": us(sum(end - start for start, end in intervals)),
            "device_interval_union_us": us(interval_union_ns(intervals)),
            "async_copy_span_raw_us": us(max(end for _, end in intervals) - origin - min(ns(row["host_start_us"]) for row in selected)) if intervals and all_linked else (0 if not selected else ""),
            "async_copy_span_us": us(max(end for _, end in intervals) - origin - min(ns(row["host_start_us"]) for row in selected)) if intervals and all_linked and not anomaly_count else (0 if not selected else ""),
            "completion_after_phase_raw_us": us(max(0, max(end for _, end in intervals) - right)) if intervals and all_linked else (0 if not selected else ""),
            "completion_after_phase_us": us(max(0, max(end for _, end in intervals) - right)) if intervals and all_linked and not anomaly_count else (0 if not selected else ""),
        })
    if unified:
        for row in rows:
            row["host_to_device_complete_raw_us"] = row["host_to_device_complete_us"] = ""
        for row in phase_rows:
            for field in ("async_copy_span_raw_us", "async_copy_span_us", "completion_after_phase_raw_us", "completion_after_phase_us"):
                row[field] = ""
    summaries = []
    for phase_name in phase_names:
        selected_phases = [row for row in phase_rows if row["phase"] == phase_name]
        selected = [row for row in rows if row["phase"] == phase_name]
        for purpose in ["ALL"] + sorted({row["purpose"] for row in selected}):
            subset = selected if purpose == "ALL" else [row for row in selected if row["purpose"] == purpose]
            durations = [row["device_duration_sum_us"] for row in subset if row["device_duration_sum_us"] != ""]
            summary = {"phase": phase_name, "purpose": purpose, "phase_call_count": len(selected_phases),
                       "copy_count": len(subset), "linked_copy_count": len(durations),
                       "h2d_count": sum(row["copy_kind"] == "H2D" for row in subset),
                       "d2d_count": sum(row["copy_kind"] == "D2D" for row in subset),
                       "complete_chain_count": sum(row["chain_status"] == "complete" for row in subset),
                       "cross_clock_anomaly_count": sum(row["cross_clock_status"] == "noncausal_timestamps" for row in subset),
                       "host_duration_sum_us": round(sum(row["host_duration_us"] for row in subset), 6),
                       "device_duration_sum_us": round(sum(durations), 6),
                       "device_avg_per_phase_call_us": round(sum(durations) / len(selected_phases), 6) if selected_phases else "",
                       "async_copy_span_raw_avg_us": "",
                       "async_copy_span_avg_us": "", "async_copy_span_max_us": "", "async_copy_span_valid_count": 0}
            if purpose == "ALL":
                values = [row["async_copy_span_us"] for row in selected_phases if row["async_copy_span_us"] != ""]
                raw_values = [row["async_copy_span_raw_us"] for row in selected_phases if row["async_copy_span_raw_us"] != ""]
                summary["async_copy_span_raw_avg_us"] = round(sum(raw_values) / len(raw_values), 6) if raw_values else ""
                summary.update(async_copy_span_avg_us=round(sum(values) / len(values), 6) if values else "",
                               async_copy_span_max_us=max(values) if values else "", async_copy_span_valid_count=len(values))
            summaries.append(summary)
    item_groups = defaultdict(list)
    for row in rows:
        item_groups[(row["phase"], row["purpose"], row["purpose_copy_ordinal"], row["tensor_signature"], row["host_op"])].append(row)
    items = []
    for key, subset in sorted(item_groups.items()):
        item = {"phase": key[0], "purpose": key[1], "purpose_copy_ordinal": key[2],
            "host_op": key[4], "copy_kind": subset[0]["copy_kind"], "direction": subset[0]["direction"],
                "tensor_signature": key[3], "count": len(subset),
                "source_data_candidates": subset[0]["source_data_candidates"],
                "identity_evidence": "ordinal within purpose per phase; not a verified variable identity"}
        for field in ("host_duration_us", "enqueue_duration_us", "dequeue_duration_us",
                      "enqueue_to_dequeue_start_us", "enqueue_end_to_dequeue_start_us",
                      "api_duration_sum_us", "device_duration_sum_us", "host_to_device_complete_us"):
            values = [Decimal(str(row[field])) for row in subset if row[field] != ""]
            item[field + "_valid_count"] = len(values)
            item[field + "_sum"] = sum(values) if values else ""
            item[field + "_mean"] = round(sum(values) / len(values), 6) if values else ""
            item[field + "_max"] = max(values) if values else ""
        items.append(item)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, output, empty_fields in (
        ("preparation_copy_details.csv", rows, ["copy_id", "execution_id", "phase"]),
        ("preparation_copy_phases.csv", phase_rows, ["execution_id", "phase"]),
        ("preparation_copy_summary.csv", summaries, ["phase", "purpose"]),
        ("preparation_copy_items.csv", items, ["phase", "purpose", "purpose_copy_ordinal"]),
    ):
        write_csv(directory / filename, output, list(output[0]) if output else empty_fields)
    metadata = {
        "scope": "acl_memcpy_host_to_device and aclnnInplaceCopy inside runner.execute_model / _prepare_inputs or _build_attention_metadata; all uniquely flow-linked device tasks, including compute kernels",
        "origin_us": str(Decimal(origin) / 1000), "execution_count": len(executions),
        "copy_count": len(rows), "h2d_count": sum(row["copy_kind"] == "H2D" for row in rows),
        "d2d_count": sum(row["copy_kind"] == "D2D" for row in rows),
        "complete_chain_count": sum(row["chain_status"] == "complete" for row in rows),
        "other_inplace_copy_cpu_counts": dict(phase_other_copies),
        "cross_clock_anomaly_count": sum(row["cross_clock_status"] == "noncausal_timestamps" for row in rows),
        "association": "Host anchored; unique torch_to_npu device endpoints; enqueue containment; pid/correlation_id queue pairing; connection_id plus same dequeue tid/API containment",
        "timing": "async_copy_span is first host H2D start to last linked device completion per phase; includes CPU gaps and scheduling, not pure transfer or critical-path cost. Blank if a host lacks device links or any device starts before its host/API; raw values retained without correction. Zero means no explicit H2D. Queue end-to-start is signed; API/device can overlap. Passing ordering checks does not certify clock alignment.",
        "coverage": "aclnnInplaceCopy is classified D2D by operator semantics, not per-address verification. Linked compute kernels are included without double counting. Complete chain requires aclrtMemcpyAsync for every linked task; compute-kernel paths can be device-linked but chain-incomplete. D2H, draft, other host operators and other execute_model substeps are excluded. Exact tensor names and bytes are not invented.",
    }
    metadata["timing"] = metadata["timing"].replace("host H2D", "host copy").replace("no explicit H2D", "no selected copy")
    metadata.update(causal_attribution="step_attribution.json", trace_digest=associations["trace_digest"],
                    timing_mode="unified_no_cross_clock_durations" if unified else "legacy_raw_cross_clock_differences_not_latency")
    if unified:
        metadata["timing"] = "Host/device clock comparability unverified: cross-clock duration fields are blank. Same-device durations and union remain available. Execution IDs come from shared CPU candidates."
    (directory / "preparation_copy_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    return rows




def analyze(args, *, associations=None, events=None):
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    layer_mapping = configured_layers(config)
    layer_count = len(layer_mapping)
    kernels = read_kernels(args.profile / "kernel_details.csv")
    require(kernels, "No kernels")
    origin = kernels[0]["start"]
    lookup = {
        (kernel["Stream ID"], kernel["start"], kernel["Name"]): kernel
        for kernel in kernels
    }
    pre_counts = Counter(
        kernel["Stream ID"] for kernel in kernels if kernel["Name"] == "HcPre"
    )
    require(pre_counts, "No HcPre markers")
    primary_stream = args.main_stream or pre_counts.most_common(1)[0][0]
    events = load_trace(args.profile / "trace_view.json") if events is None else events
    associations = build_associations(events) if associations is None else associations
    export_data_copies(events, args.output, origin, associations=associations)
    kernel_candidates = defaultdict(list)
    for kernel in kernels:
        kernel_candidates[(kernel["Stream ID"], kernel["start"], kernel["Name"])].append(kernel)
    event_kernels = {}
    kernel_associations = {}
    association_by_index = {row["source_index"]: row for row in associations["events"]}
    for index, row in association_by_index.items():
        matches = [kernel for offset in (0, -1, 1)
                   for kernel in kernel_candidates.get((str(row["stream"]), row["start_ns"] + offset, row["name"]), [])]
        if len(matches) == 1:
            require(matches[0]["uid"] not in kernel_associations, "Multiple trace device events match one CSV kernel; attribution is ambiguous")
            event_kernels[index] = matches[0]
            kernel_associations[matches[0]["uid"]] = row
    main_groups, main_forwards, draft_groups, draft_calls, draft_forwards = [], [], [], [], []
    for forward in associations["forwards"]:
        if forward["association_confidence"] == "conflict":
            continue
        group = list({event_kernels[i]["uid"]: event_kernels[i]
                      for i in forward["member_indices"] if i in event_kernels}.values())
        if forward["role"] == "main_candidate" and any(k["Name"] == "HcPre" and k["Stream ID"] == primary_stream for k in group):
            main_groups.append(group)
            main_forwards.append(forward)
        elif forward["role"] == "draft_mtp_candidate":
            draft_groups.append({k["uid"]: k for k in group})
            draft_calls.append(events[forward["source_call_index"]])
            draft_forwards.append(forward)
    require(main_groups, "No complete main graph groups; cannot safely split forward")
    require(sum(k["Name"] == "HcPre" and k["Stream ID"] == primary_stream
                for group in main_groups for k in group) == pre_counts[primary_stream],
            "Some main HcPre markers lack complete graph membership")
    forward_rows = []
    stage_rows = []
    operator_rows = []
    covered = set()
    owners = {}

    def add_forward(
        forward_id, model, group, stream, expected_layers, boundary, host_call=None
    ):
        group = list({kernel["uid"]: kernel for kernel in group}.values())
        for kernel in group:
            require(kernel["uid"] not in owners, f"Kernel {kernel['uid']} belongs to multiple forwards")
            owners[kernel["uid"]] = forward_id
        primary = [kernel for kernel in group if kernel["Stream ID"] == stream]
        boundaries = pairs(primary)
        require(
            len(boundaries) == expected_layers * 2,
            f"{forward_id}: expected {expected_layers * 2} sublayers",
        )
        first_kernel = min(group, key=lambda kernel: (kernel["start"], kernel["uid"]))
        last_kernel = max(group, key=lambda kernel: (kernel["end"], kernel["uid"]))
        begin = first_kernel["start"]
        end = last_kernel["end"]
        forward_rows.append(
            {
                "forward_id": forward_id,
                "model": model,
                "start_us": us(begin - origin),
                "end_us": us(end - origin),
                "start_timestamp_ns": begin,
                "end_timestamp_ns": end,
                "start_operator": first_kernel["Name"],
                "start_stream_id": first_kernel["Stream ID"],
                "start_task_id": first_kernel["Task ID"],
                "end_operator": last_kernel["Name"],
                "end_stream_id": last_kernel["Stream ID"],
                "end_task_id": last_kernel["Task ID"],
                "wall_time_us": us(end - begin),
                "boundary_method": boundary,
                "host_forward_wall_us": host_call.get("dur", "") if host_call else "",
            }
        )
        intervals = []
        if begin < boundaries[0][0]:
            intervals.append((begin, boundaries[0][0], "input", "", "", ""))
        for index, (left, right) in enumerate(boundaries):
            layer = index // 2
            phase = "attention" if index % 2 == 0 else "moe"
            ratio = layer_mapping[layer]["compress_ratio"] if model == "main" else ""
            kind = layer_mapping[layer]["layer_type"] if model == "main" else "unknown"
            names = [
                kernel["Name"] for kernel in primary if left <= kernel["start"] < right
            ]
            if phase == "attention":
                require(
                    names.count("KvQuantSparseAttnSharedkv") == 1,
                    f"{forward_id}/{layer}: attention marker mismatch",
                )
            else:
                require(
                    names.count("MoeDistributeDispatchV3") == 1
                    and names.count("MoeDistributeCombineV3") == 1,
                    f"{forward_id}/{layer}: MoE marker mismatch",
                )
            intervals.append((left, right, phase, layer, ratio, kind))
            next_start = (
                boundaries[index + 1][0] if index + 1 < len(boundaries) else end
            )
            if next_start > right:
                intervals.append(
                    (
                        right,
                        next_start,
                        "between_stages" if index + 1 < len(boundaries) else "output",
                        "",
                        "",
                        "",
                    )
                )
        member_ids = {kernel["uid"] for kernel in group}
        for stage_index, (left, right, phase, layer, ratio, kind) in enumerate(
            intervals
        ):
            stage_id = f"{forward_id}.{stage_index:02d}"
            selected = stage_members(group, left, right)
            total = 0
            for kernel in selected:
                overlap = min(right, kernel["end"]) - max(left, kernel["start"])
                covered.add(kernel["uid"])
                total += kernel["duration"]
                operator_rows.append(
                    {
                        "forward_id": forward_id,
                        "stage_id": stage_id,
                        "model": model,
                        "layer_id": layer,
                        "layer_type": kind,
                        "stage": phase,
                        "stage_wall_time_us": us(right - left),
                        "kernel_id": kernel["uid"],
                        "stream_id": kernel["Stream ID"],
                        "task_id": kernel["Task ID"],
                        "name": kernel["Name"],
                        "start_us": us(kernel["start"] - origin),
                        "end_us": us(kernel["end"] - origin),
                        "duration_us": us(kernel["duration"]),
                        "in_stage_us": us(overlap),
                        "crosses_stage_boundary": overlap < kernel["duration"],
                        "association": "forward_member"
                        if kernel["uid"] in member_ids
                        else "temporal_only",
                        "input_shapes": kernel.get("Input Shapes", ""),
                        "input_dtypes": kernel.get("Input Data Types", ""),
                        "output_shapes": kernel.get("Output Shapes", ""),
                        "output_dtypes": kernel.get("Output Data Types", ""),
                        "input_formats": kernel.get("Input Formats", ""),
                        "output_formats": kernel.get("Output Formats", ""),
                        "accelerator_core": kernel.get("Accelerator Core", ""),
                        "compute_step": compute_step(kernel, phase, config, model)[0],
                        "step_evidence": compute_step(kernel, phase, config, model)[1],
                        **{field: kernel.get(field, "") for field in PERF_FIELDS},
                        **bound_fields(kernel),
                    }
                )
            stage_rows.append(
                {
                    "forward_id": forward_id,
                    "stage_id": stage_id,
                    "model": model,
                    "layer_id": layer,
                    "compress_ratio": ratio,
                    "layer_type": kind,
                    "stage": phase,
                    "start_us": us(left - origin),
                    "end_us": us(right - origin),
                    "wall_time_us": us(right - left),
                    "kernel_count": len(selected),
                    "kernel_duration_sum_us": us(total),
                    "boundary_method": "HcPre_to_HcPost"
                    if phase in ("attention", "moe")
                    else "between_measured_boundaries",
                }
            )
        require(
            sum(right - left for left, right, *_ in intervals) == end - begin,
            f"{forward_id}: stage walls do not partition forward",
        )

    for index, group in enumerate(main_groups):
        add_forward(
            f"main_{index:03d}",
            "main",
            group,
            primary_stream,
            layer_count,
            "graph_membership_and_repeated_start_task_span",
        )

    other_streams = [stream for stream in pre_counts if stream != primary_stream]
    require(len(other_streams) <= 1, "Multiple draft streams require explicit mapping")
    if other_streams:
        stream = other_streams[0]
        for index, call in enumerate(draft_calls):
            group = list(draft_groups[index].values())
            require(group, f"draft_{index}: no causally linked device kernels")
            actual_pairs = pairs([kernel for kernel in group if kernel["Stream ID"] == stream])
            require(actual_pairs and len(actual_pairs) % 2 == 0,
                    f"draft_{index}: incomplete linked sublayer pairs")
            add_forward(f"draft_{index:03d}", "draft", group, stream, len(actual_pairs) // 2,
                        "torch_to_npu_linked_kernel_span", call)

    canonical_steps = {step["cpu_step_id"]: step for step in associations["steps"]}
    canonical_forwards = {forward["device_forward_id"]: forward for forward in associations["forwards"]}
    forward_mapping = {f"main_{i:03d}": f for i, f in enumerate(main_forwards)}
    forward_mapping.update({f"draft_{i:03d}": f for i, f in enumerate(draft_forwards)})
    for row in forward_rows + stage_rows + operator_rows:
        forward = forward_mapping[row["forward_id"]]
        row.update(device_forward_id=forward["device_forward_id"],
                   cpu_step_ids=";".join(forward["cpu_step_ids"]),
                   forward_association_confidence=forward["association_confidence"],
                   step_association_confidence=forward["step_association_confidence"],
                   completeness=forward["completeness"])
        if "kernel_id" in row:
            association = kernel_associations.get(row["kernel_id"], {})
            row.update(source_event_id=association.get("event_id", ""),
                       cpu_step_ids=";".join(association.get("cpu_step_ids", [])),
                       causal_association=association.get("association_confidence", "unknown"))
        semantics = canonical_semantics(canonical_steps, canonical_forwards,
                                        filter(None, row["cpu_step_ids"].split(";")), [row["device_forward_id"]])
        row.update(semantics, execution_phase=semantics["phase"])

    unmatched = [
        {
            "kernel_id": kernel["uid"],
            "stream_id": kernel["Stream ID"],
            "name": kernel["Name"],
            "start_us": us(kernel["start"] - origin),
            "duration_us": us(kernel["duration"]),
            "reason": "not_assigned_to_forward_stage",
        }
        for kernel in kernels
        if kernel["uid"] not in covered
    ]
    require(
        len(covered) + len(unmatched) == len(kernels),
        "Kernel coverage accounting failed",
    )
    aggregates = {}
    for row in operator_rows:
        key = (row["stage_id"], *(row[field] for field in IDENTITY_FIELDS))
        if key not in aggregates:
            aggregates[key] = {
                field: row[field]
                for field in (
                    "forward_id",
                    "stage_id",
                    "model",
                    "layer_id",
                    "layer_type",
                    "stage",
                    "stage_wall_time_us",
                    "device_forward_id",
                    "cpu_step_ids",
                    "execution_phase",
                    "phase",
                    "phase_evidence",
                    "execution_contract",
                    "request_phase",
                    "role",
                    "semantic_role",
                    "role_verified",
                    "role_verification_scope",
                    "role_evidence",
                    "forward_association_confidence",
                    "step_association_confidence",
                    "completeness",
                    *IDENTITY_FIELDS,
                )
            }
            aggregates[key].update(
                count=0,
                total_duration_us=0.0,
                in_stage_sum_us=0.0,
                max_duration_us=0.0,
                temporal_only_count=0,
                metric_rows=[],
            )
        summary = aggregates[key]
        summary["metric_rows"].append(row)
        summary["count"] += 1
        summary["total_duration_us"] += row["duration_us"]
        summary["in_stage_sum_us"] += row["in_stage_us"]
        summary["max_duration_us"] = max(summary["max_duration_us"], row["duration_us"])
        summary["temporal_only_count"] += row["association"] == "temporal_only"
    for summary in aggregates.values():
        summary["cpu_step_ids"] = ";".join(sorted({sid for row in summary["metric_rows"] for sid in row["cpu_step_ids"].split(";") if sid}))
        semantics = canonical_semantics(canonical_steps, canonical_forwards,
                                        filter(None, summary["cpu_step_ids"].split(";")), [summary["device_forward_id"]])
        summary.update(semantics, execution_phase=semantics["phase"])
        summary.update(performance_summary(summary.pop("metric_rows")))
        summary["avg_duration_us"] = round(
            summary["total_duration_us"] / summary["count"], 6
        )
        summary["total_duration_us"] = round(summary["total_duration_us"], 6)
        summary["in_stage_sum_us"] = round(summary["in_stage_sum_us"], 6)
    summary_rows = sorted(
        aggregates.values(),
        key=lambda row: (row["stage_id"], -row["total_duration_us"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("forwards.csv", forward_rows),
        ("stages.csv", stage_rows),
        ("layer_type_mapping.csv", layer_mapping),
        ("stage_operator_summary.csv", summary_rows),
        ("stage_operators.csv", operator_rows),
        ("unassigned_operators.csv", unmatched),
    ):
        fields = list(rows[0]) if rows else ["kernel_id"]
        write_csv(args.output / filename, rows, fields)
    metadata_semantics = canonical_semantics(canonical_steps, canonical_forwards, canonical_steps, canonical_forwards)
    metadata = {
        "profile": str(args.profile.resolve()),
        "config": str(args.config.resolve()),
        "timestamp_origin_us": str(Decimal(origin) / 1000),
        "main_stream": primary_stream,
        "main_forward_count": len(main_groups),
        "draft_forward_count": len(draft_calls),
        "kernels_total": len(kernels),
        "kernels_in_windows": len(covered),
        "kernels_outside_windows": len(unmatched),
        "validation": "passed",
        "classification_source": "config.compress_ratios",
        "operator_schema_version": 3,
        "causal_attribution": "step_attribution.json",
        "trace_digest": associations["trace_digest"],
        "legacy_forward_ids": "main_N/draft_N remain stage-local aliases; device_forward_id is canonical",
        "execution_phase": "per_step" if metadata_semantics["phase"] == "mixed" else metadata_semantics["phase"],
        "role_verified": metadata_semantics["role_verified"],
        "runtime_source_confirmation": runtime_confirmation_summary(associations),
        "runtime_evidence": associations.get("runtime_evidence"),
        "draft_role": "draft_mtp_candidate; source model role verification is per canonical forward, independent of inferred device membership",
        "operator_scope": "forward_members_only",
        "pressure_hint_method": "Maximum valid resource ratio, no threshold; exact ties retained. Per-core missing/all-zero ratios include accelerator-aware reasons in hint and ratio columns; overall bound remains Unknown. Summaries compare per-field arithmetic means.",
        "metric_aggregation": "Arithmetic mean/max of finite nonnegative samples, ratios in [0,1], cube utilization in [0,100], with per-field valid counts; missing/invalid values are not zero.",
        "notes": [
            "Main layer types come only from config: 128=HCA, 4=CSA, 0=SWA; Indexer presence is not a condition.",
            "Layer ids follow device execution order mapped to config; runtime source confirmation, when present, is separately scoped and does not certify complete membership.",
            "Draft layer ids are local execution ordinals, not target layer ids.",
            "Draft kernel span follows torch_to_npu sources inside the Python dspark forward call.",
            "Both forward wall times describe device kernel spans, not request latency or full CPU execution.",
            "Tasks outside model forward (metadata preparation, sampling, etc.) remain unassigned.",
            "Operators must belong to the forward graph/CPU flow AND intersect the stage; auxiliary streams are retained.",
            "Temporal-only is not causal ownership; even graph membership does not prove substage ownership.",
            "Full durations are never overlap-subtracted. Cross-boundary kernels appear in multiple stages.",
            "Deduplicate kernel_id for global totals; in_stage_us is the interval intersection only.",
            "Wall time includes gaps. Operator duration sum can exceed wall time.",
            "kernel_details omits event waits and some memcpy tasks; these are not in operator totals.",
        ],
    }
    (args.output / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


def export_top20_scope(directory, filename, scopes, limit: int | None = 20, output=None):
    destination = Path(output) if output is not None else directory
    with (directory / "stage_operators.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    require(
        rows and all(field in rows[0] for field in IDENTITY_FIELDS)
        and "aic_mac_ratio" in rows[0],
        "Old operator schema: rerun analysis with --profile and --config before exporting Top20",
    )
    rows = [row for row in rows if row["association"] == "forward_member"]
    canonical_steps, canonical_events, canonical_forwards = {}, {}, {}
    association_path = directory / "step_attribution.json"
    if association_path.is_file():
        try:
            canonical_model = json.loads(association_path.read_text(encoding="utf-8-sig"))
            canonical_steps, canonical_events, canonical_forwards = validate_model(canonical_model)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    with (directory / "stages.csv").open(encoding="utf-8-sig", newline="") as handle:
        stages = list(csv.DictReader(handle))
    output = []
    for model, layer_type, stage in scopes:

        def matches(row, model=model, layer_type=layer_type, stage=stage):
            return (
                row["model"] == model
                and (layer_type == "all" or row["layer_type"] == layer_type)
                and (
                    stage == "all"
                    or row["stage"] == stage
                    or (
                        stage == "attention+moe"
                        and row["stage"] in ("attention", "moe")
                    )
                )
            )

        selected_stages = [row for row in stages if matches(row)]
        forward_count = len({row["forward_id"] for row in selected_stages})
        layer_count = (
            len(
                {
                    (row["forward_id"], row["layer_id"])
                    for row in selected_stages
                    if row["layer_id"] != ""
                }
            )
            if stage in ("attention", "moe", "attention+moe")
            else 0
        )
        require(forward_count > 0, f"No stage records for {model}/{layer_type}/{stage}")
        unique = {}
        for row in rows:
            if matches(row):
                unique.setdefault(row["kernel_id"], row)
        groups = defaultdict(list)
        for row in unique.values():
            groups[(row["stage"], *(row[field] for field in IDENTITY_FIELDS))].append(row)
        total = sum(
            (Decimal(row["duration_us"]) for row in unique.values()), Decimal(0)
        )
        summaries = []
        for occurrences in groups.values():
            durations = [Decimal(row["duration_us"]) for row in occurrences]
            elapsed = sum(durations)
            sources = [canonical_events.get(row.get("source_event_id"), {}) for row in occurrences]
            forward_ids = [fid for source in sources for fid in source.get("device_forward_ids", [])] if canonical_events else []
            semantics = canonical_semantics(canonical_steps, canonical_forwards,
                                            [sid for source in sources for sid in source.get("cpu_step_ids", [])],
                                            forward_ids + ([""] if any(not source for source in sources) else []))
            summaries.append(
                {
                    "model": model,
                    "layer_type": layer_type,
                    "stage": stage,
                    "operator_stage": occurrences[0]["stage"],
                    **{field: occurrences[0][field] for field in IDENTITY_FIELDS},
                    "count": len(occurrences),
                    "device_forward_ids": ";".join(sorted({row["device_forward_id"] for row in occurrences if row.get("device_forward_id")})),
                    "cpu_step_ids": ";".join(sorted({sid for row in occurrences for sid in row.get("cpu_step_ids", "").split(";") if sid})),
                    "source_event_ids": ";".join(sorted({row["source_event_id"] for row in occurrences if row.get("source_event_id")})),
                    **semantics,
                    "execution_phase": semantics["phase"],
                    "step_association_qualities": ";".join(sorted({row.get("causal_association", "unknown") for row in occurrences})),
                    "total_duration_us": elapsed,
                    "forward_count": forward_count,
                    "layer_instance_count": layer_count or "",
                    "avg_per_forward_us": round(elapsed / forward_count, 6),
                    "avg_per_layer_instance_us": round(elapsed / layer_count, 6)
                    if layer_count
                    else "",
                    "avg_duration_us": round(elapsed / len(occurrences), 6),
                    "max_duration_us": max(durations),
                    "kernel_time_share_pct": round(elapsed / total * 100, 6)
                    if total
                    else 0,
                    "denominator_us": total,
                    "denominator": "legacy_scope_cumulative_unique_forward_member_kernel_time",
                    "statistics_scope": "legacy_forward_stage_scope_not_canonical_cpu_step",
                    "canonical_report": "step_operator_report.html",
                    "shape_dtype_count": len(
                        {
                            (row["input_shapes"], row["input_dtypes"], row["output_shapes"], row["output_dtypes"])
                            for row in occurrences
                        }
                    ),
                    "temporal_only_count": sum(
                        row["association"] == "temporal_only" for row in occurrences
                    ),
                    **performance_summary(occurrences),
                }
            )
        for rank, summary in enumerate(
            sorted(summaries, key=lambda row: (-row["total_duration_us"], row["name"]))[
                :limit
            ],
            1,
        ):
            output.append(dict(rank=rank, **summary))
    require(output, f"No operators found for {filename}")
    path = destination / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, output, list(output[0]))
    print(
        f"Wrote {len(output)} rows to {path}; full kernel durations, deduplicated per scope"
    )
    print(
        "Forward members only; shape/stream signatures are separate. Shares are kernel-time shares, not wall-time shares."
    )


def export_top20(directory, output=None):
    from .step_statistics import export_step_top
    directory = Path(directory)
    destination = Path(output) if output is not None else directory
    step_metadata = export_step_top(directory, destination)
    if step_metadata["status"] == "available" and destination.resolve() != directory.resolve():
        for filename in ARTIFACTS:
            if (directory / filename).is_file():
                shutil.copyfile(directory / filename, destination / filename)
    with (directory / "stage_operators.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("association") == "forward_member"]
    if not rows:
        for filename in ("attention_top20.csv", "layer_top20.csv", "forward_top20.csv", "stage_top20.csv", "operator_signature_summary.csv"):
            write_csv(destination / filename, [], ["model", "layer_type", "stage", "rank", "name"])
        return
    kinds = sorted({row["layer_type"] for row in rows
                    if row["model"] == "main" and row["stage"] == "attention"})
    if kinds:
        export_top20_scope(directory, "attention_top20.csv",
                           [("main", kind, "attention") for kind in kinds], output=output)
        export_top20_scope(directory, "layer_top20.csv",
                           [("main", kind, "attention+moe") for kind in kinds], output=output)
    models = sorted({row["model"] for row in rows})
    export_top20_scope(directory, "forward_top20.csv",
                       [(model, "all", "all") for model in models], output=output)
    stage_scopes = sorted({(row["model"], row["layer_type"] or "all", row["stage"]) for row in rows})
    export_top20_scope(directory, "stage_top20.csv", stage_scopes, output=output)
    export_top20_scope(directory, "operator_signature_summary.csv", stage_scopes, limit=None, output=output)
