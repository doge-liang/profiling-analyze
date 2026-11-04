from profiling_analyze.stages import *
from tests.support import scratch_directory
import unittest
import io
from contextlib import redirect_stdout

def run_regressions():
    require(interval_union_ns([(0, 10), (5, 15), (20, 25)]) == 20, "Copy union must remove overlap")
    with scratch_directory() as temporary:
        copy_events = [
            {"ph": "X", "cat": "python_function", "name": "/model_runner_v1.py(1): execute_model", "pid": 1, "tid": 2, "ts": 0, "dur": 15},
            {"ph": "X", "cat": "python_function", "name": "/model_runner_v1.py(2): _prepare_inputs", "pid": 1, "tid": 2, "ts": 0, "dur": 10},
            {"ph": "X", "cat": "python_function", "name": "/model_runner_v1.py(3): _build_attention_metadata", "pid": 1, "tid": 2, "ts": 10, "dur": 5},
            {"ph": "X", "cat": "python_function", "name": "/block_table.py(1): commit_block_table", "pid": 1, "tid": 2, "ts": 0, "dur": 10},
            {"ph": "X", "cat": "cpu_op", "name": "acl_memcpy_host_to_device", "pid": 1, "tid": 2, "ts": 1, "dur": 4},
            {"ph": "s", "cat": "async_npu", "name": "torch_to_npu", "id": 7, "pid": 1, "tid": 2, "ts": 2},
            {"ph": "f", "cat": "async_npu", "name": "torch_to_npu", "id": 7, "pid": 9, "tid": 3, "ts": 20},
            {"ph": "X", "name": "MEMCPY_ASYNC", "pid": 9, "tid": 3, "ts": 20, "dur": 5, "args": {"Physic Stream Id": 3}},
            {"ph": "X", "name": "MEMCPY_ASYNC", "pid": 9, "tid": 4, "ts": 22, "dur": 5, "args": {"Physic Stream Id": 4}},
        ]
        copies = export_data_copies(copy_events, Path(temporary), 0)
        require(len(copies) == 1 and copies[0]["purpose"] == "kv_block_table", "Scoped H2D attribution failed")
        require(copies[0]["chain_status"] == "incomplete", "Missing queue chain must remain incomplete")
        with (Path(temporary) / "preparation_copy_phases.csv").open(encoding="utf-8-sig") as handle:
            total = next(csv.DictReader(handle))
        require(Decimal(total["device_duration_sum_us"]) == 5 and Decimal(total["async_copy_span_us"]) == 24, "H2D phase timing mismatch")
        copy_events[7]["args"]["connection_id"] = 99
        copy_events.extend([
            {"ph": "X", "name": "Enqueue@acl_memcpy_host_to_device", "pid": 1, "tid": 2, "ts": 2, "dur": 1, "args": {"correlation_id": 8}},
            {"ph": "X", "name": "Dequeue@acl_memcpy_host_to_device", "pid": 1, "tid": 3, "ts": 6, "dur": 5, "args": {"correlation_id": 8}},
            {"ph": "X", "name": "AscendCL@aclrtMemcpyAsync", "pid": 8, "tid": 3, "ts": 7, "dur": 3, "args": {"connection_id": 99}},
            {"ph": "X", "name": "Dequeue@acl_memcpy_host_to_device", "pid": 2, "tid": 3, "ts": 6, "dur": 5, "args": {"correlation_id": 8}},
            {"ph": "X", "cat": "cpu_op", "name": "acl_memcpy_host_to_device", "pid": 1, "tid": 2, "ts": 30, "dur": 1},
        ])
        copies = export_data_copies(copy_events, Path(temporary), 0)
        require(len(copies) == 1 and copies[0]["chain_status"] == "complete", "Full chain or scope filtering failed")
        require(copies[0]["enqueue_to_dequeue_start_us"] == 4 and copies[0]["api_duration_sum_us"] == 3, "Queue/API duration mismatch")
        copy_events[6]["ts"] = 6
        copy_events[7]["ts"] = 6
        copies = export_data_copies(copy_events, Path(temporary), 0)
        require(copies[0]["cross_clock_status"] == "noncausal_timestamps" and copies[0]["host_to_device_complete_us"] == "", "Device before API must invalidate latency")
        require(copies[0]["device_duration_sum_us"] == 5, "Clock anomaly must preserve device duration")
        copy_events[6]["ts"] = 20
        copy_events[7]["ts"] = 20
        copy_events.append({"ph": "X", "cat": "cpu_op", "name": "acl_memcpy_host_to_device", "pid": 1, "tid": 2, "ts": 8, "dur": 1})
        copies = export_data_copies(copy_events, Path(temporary), 0)
        require(len(copies) == 2 and copies[1]["device_link_status"] == "missing_or_ambiguous", "Missing device link must preserve host call")
        with (Path(temporary) / "preparation_copy_phases.csv").open(encoding="utf-8-sig") as handle:
            phase_results = list(csv.DictReader(handle))
        require(phase_results[0]["async_copy_span_us"] == "", "Incomplete device coverage must not yield a complete phase span")
        require(phase_results[1]["h2d_count"] == "0", "Zero-H2D metadata phase must remain visible")
        copy_events.extend([
            {"ph": "X", "cat": "cpu_op", "name": "aclnnInplaceCopy", "pid": 1, "tid": 2, "ts": 11, "dur": 2},
            {"ph": "s", "cat": "async_npu", "name": "torch_to_npu", "id": 88, "pid": 1, "tid": 2, "ts": 11},
            {"ph": "f", "cat": "async_npu", "name": "torch_to_npu", "id": 88, "pid": 9, "tid": 3, "ts": 40},
            {"ph": "X", "name": "aclnnInplaceCopy_CopyKernel", "pid": 9, "tid": 3, "ts": 40, "dur": 3, "args": {"Physic Stream Id": 3}},
        ])
        copies = export_data_copies(copy_events, Path(temporary), 0)
        inplace = next(row for row in copies if row["copy_kind"] == "D2D")
        require(inplace["direction"] == "D2D" and inplace["device_duration_sum_us"] == 3, "Inplace compute task must be classified D2D by operator semantics")
        require(inplace["device_non_memcpy_count"] == 1, "Copy kernel must not be discarded")
        with (Path(temporary) / "preparation_copy_phases.csv").open(encoding="utf-8-sig") as handle:
            phase_results = list(csv.DictReader(handle))
        require(phase_results[1]["d2d_count"] == "1" and phase_results[1]["h2d_count"] == "0", "D2D and H2D counts must remain distinct")
    for accelerator, expected in (
        ("AI_CORE", "no_recorded_AIV_activity:AI_CORE"),
        ("AI_CPU", "not_applicable:AI_CPU"),
        ("MIX_AIC", "unknown:AIV_ratios_all_zero"),
        ("MIX_AIV", "unknown:AIV_ratios_all_zero"),
        ("AI_VECTOR_CORE", "unknown:AIV_ratios_all_zero"),
    ):
        sample_metrics = {"accelerator_core": accelerator, "aiv_vec_ratio": "0"}
        fields = bound_fields(sample_metrics)
        require(fields["aiv_pressure_hint"] == expected, "AIV reason mismatch")
        require(fields["aiv_bound_ratio"] not in (0, ""), "AIV ratio needs an explicit reason")
        require(performance_summary([sample_metrics])["aiv_pressure_hint"] == expected, "Summary must retain AIV reason")
    require(bound_fields({"Accelerator Core": "AI_CORE"})["aiv_bound_ratio"] == "N/A:AIV_metrics_missing_or_invalid", "Missing AIV counters must not imply inactivity")
    require(bound_fields({"accelerator_core": "AI_CORE", "aiv_vec_ratio": "0.2"})["aiv_bound_ratio"] == Decimal("0.2"), "Positive AIV measurements must be preserved")
    layers = configured_layers(
        {"num_hidden_layers": 3, "compress_ratios": [128, 4, 0, 99]}
    )
    require(
        [row["layer_type"] for row in layers] == ["HCA", "CSA", "SWA"],
        "Layer classification must use config only and ignore unused trailing entries",
    )
    for invalid in (
        {"num_hidden_layers": 2, "compress_ratios": [128]},
        {"num_hidden_layers": 1, "compress_ratios": [99]},
    ):
        try:
            configured_layers(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid layer config must fail")
    require(
        ns("1789006539822335.455 ") == 1789006539822335455, "Timestamp precision lost"
    )
    sample = [
        {"Name": "HcPre", "start": 1000, "end": 1100},
        {"Name": "HcPost", "start": 2000, "end": 2100},
    ]
    require(pairs(sample) == [(1000, 2100)], "Pair detection failed")
    auxiliary = {"Name": "auxiliary", "start": 1500, "end": 1700}
    unrelated = {"Name": "unrelated", "start": 1600, "end": 1800}
    selected = stage_members(sample + [auxiliary], 1000, 2100)
    require(auxiliary in selected and unrelated not in selected, "Forward ownership failed")
    require(stage_members([unrelated], 1800, 2000) == [], "Touching boundary must not overlap")
    require(metric_number("N/A") is None, "Missing metrics must not become zero")
    metrics = performance_summary([{"aiv_vec_ratio": "0.8"}, {"aiv_vec_ratio": "N/A"}])
    require(metrics["aiv_vec_ratio_mean"] == Decimal("0.8"), "Missing metric biased mean")
    require(metrics["aiv_vec_ratio_valid_count"] == 1, "Invalid metric sample count")
    require(pressure_hint({"aic_mac_ratio": "0.2", "aic_mte2_ratio": "0.95"}, "aic") == "bound:mte2", "MTE bound failed")
    for accelerator in ("AI_VECTOR_CORE", "AI_CPU", "MIX_AIC", "MIX_AIV", ""):
        sample_metrics = {"accelerator_core": accelerator, "aic_mac_ratio": "0"}
        fields = bound_fields(sample_metrics)
        require(fields["aic_bound_ratio"] not in (0, ""), "AIC zero needs an explicit reason")
        require(performance_summary([sample_metrics])["aic_pressure_hint"] == fields["aic_pressure_hint"], "Summary must preserve accelerator metadata")
        if accelerator.startswith("MIX_"):
            require(fields["aic_pressure_hint"] == "unknown:AIC_ratios_all_zero", "Mixed cores must not be classified as AIV-only")
    require(bound_fields({})["aic_bound_ratio"] == "N/A:AIC_metrics_missing_or_invalid", "Missing metrics need a distinct reason")
    require(bound_fields({"Accelerator Core": "AI_VECTOR_CORE", "aic_mac_ratio": "0"})["aic_pressure_hint"] == "not_applicable:AIV_only", "Raw profiler core type must be recognized")
    require(bound_fields({"accelerator_core": "AI_VECTOR_CORE", "aic_mac_ratio": "0.2"})["aic_bound_ratio"] == Decimal("0.2"), "Nonzero measurements must not be discarded")
    require(pressure_hint({"aic_mac_ratio": "0.2", "aic_mte2_ratio": "0.19"}, "aic") == "bound:mac", "Low ratios must select only the maximum")
    require(pressure_hint({"aic_mac_ratio": "0.8", "aic_mte2_ratio": "0.75"}, "aic") == "bound:mac", "Nearby ratios must not tie")
    require(pressure_hint({"aic_mac_ratio": "0.8", "aic_mte2_ratio": "0.8"}, "aic") == "bound:mac+mte2", "Exact ties must be retained")
    require(resource_bound({"aiv_vec_ratio": "0"}, "aiv") == ("Unknown", Decimal(0)), "Zero ratios must be unknown")
    require(resource_bound({"aiv_vec_ratio": "N/A", "aiv_mte2_ratio": "NaN", "aiv_scalar_ratio": "1.2"}, "aiv") == ("Unknown", ""), "Invalid ratios must be excluded")
    require(resource_bound({"aic_mac_ratio": "0.2", "aiv_vec_ratio": "0.3", "cube_utilization(%)": "99", "aic_icache_miss_rate": "0.9"}) == ("bound:aiv_vec", Decimal("0.3")), "Overall bound must compare only resource ratios")
    require(performance_summary([{"aic_mac_ratio": "0.2"}, {"aic_mac_ratio": "0.4"}])["bound_ratio"] == Decimal("0.3"), "Summary bound must use mean ratios")
    shape_kernel = {"Name": "QuantMatmul", "Input Shapes": '"32,7168;1536,7168"', "Output Shapes": '"32,1536"'}
    require(compute_step(shape_kernel, "attention", {"hidden_size": 7168, "q_lora_rank": 1536}, "main")[0] == "attention.q_a_proj", "Shape classification failed")
    require(compute_step(shape_kernel, "attention", {}, "draft")[0] == "unresolved", "Draft must not use main config")
    try:
        pairs(sample[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete stages must fail")
    require(
        min(2200, 2100) - max(2000, 1000) == 100, "Cross-boundary intersection failed"
    )
    with scratch_directory() as temporary:
        directory = Path(temporary)
        rows = []
        for kernel_id, shape, association in (
            ("1", "32,1536", "forward_member"),
            ("2", "32,512", "forward_member"),
            ("3", "32,1536", "temporal_only"),
        ):
            row: dict[str, str] = dict.fromkeys(IDENTITY_FIELDS, "")
            row.update(
                model="main", layer_type="HCA", stage="attention", name="same_op",
                stream_id="25", kernel_id=kernel_id, duration_us="10",
                input_shapes="32,7168", output_shapes=shape,
                association=association, aic_mac_ratio="0.8",
            )
            rows.append(row)
        write_csv(directory / "stage_operators.csv", rows + [rows[0]], list(rows[0]))
        stages = [{"model": "main", "layer_type": "HCA", "stage": "attention", "forward_id": "main_000", "layer_id": "0"}]
        write_csv(directory / "stages.csv", stages, list(stages[0]))
        export_top20_scope(directory, "test.csv", [("main", "HCA", "attention")])
        with (directory / "test.csv").open(encoding="utf-8-sig", newline="") as handle:
            output = list(csv.DictReader(handle))
        require(len(output) == 2, "Output shapes must split reused names")
        require(
            all(row["count"] == "1" and Decimal(row["kernel_time_share_pct"]) == 50 for row in output),
            "Top20 must deduplicate kernels and exclude temporal-only rows",
        )
        require(all(Decimal(row["aic_mac_ratio_mean"]) == Decimal("0.8") for row in output), "Top20 metric export failed")
        variants = []
        for index in range(25):
            variant = rows[0].copy()
            variant.update(kernel_id=str(index), output_shapes=f"32,{index + 1}")
            variants.append(variant)
        write_csv(directory / "stage_operators.csv", variants, list(variants[0]))
        export_top20_scope(directory, "all.csv", [("main", "HCA", "attention")], limit=None)
        export_top20_scope(directory, "top.csv", [("main", "HCA", "attention")])
        with (directory / "all.csv").open(encoding="utf-8-sig", newline="") as handle:
            all_variants = list(csv.DictReader(handle))
        with (directory / "top.csv").open(encoding="utf-8-sig", newline="") as handle:
            top_variants = list(csv.DictReader(handle))
        require(len(all_variants) == 25 and len(top_variants) == 20, "Full signature export must not truncate")
        require(len({row["output_shapes"] for row in all_variants}) == 25, "Reused names must retain every output shape")
        require(sum(Decimal(row["total_duration_us"]) for row in all_variants) == 250, "Signature splitting must preserve total duration")
    print(
        "Self-test passed: config, timestamps, pairing, ownership, metrics, shape classification and Top20"
    )


class OriginalRegressionTests(unittest.TestCase):
    def test_existing_scenarios(self):
        with redirect_stdout(io.StringIO()):
            run_regressions()
