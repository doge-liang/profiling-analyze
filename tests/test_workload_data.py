import csv
import hashlib
import json
import unittest
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from profiling_analyze.workload_data import build_report, refresh_resource_ratios, RESOURCE_RATIOS
from tests.support import scratch_directory


HARDWARE = dict(name="test specification", hbm_bandwidth_bytes_s=1e12, default_assumption=True,
                counter_time_semantics="unverified")
FIELDS = ["Name", "Stream ID", "Task ID", "Model ID", "Start Time(us)", "Duration(us)",
          "Task Type", "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes",
          "Output Data Types", "Output Formats", "aic_mac_time(us)", "aiv_vec_time(us)"]
FIELDS += [field for fields in RESOURCE_RATIOS.values() for field in fields]


def fixture(step_starts=(0, 100)):
    events, steps, devices, forwards, kernels = [], [], [], [], []
    rank = "rank7"
    for ordinal, start in enumerate(step_starts):
        index = len(events)
        events.append(dict(ph="X", name="model_runner_v1.py(1): execute_model", ts=start, dur=10, pid=1, tid=1))
        steps.append(dict(cpu_step_id=f"{rank}:execute:{ordinal:03d}", source_index=index,
                          source_event_id=f"{rank}:event:{index}", execute_start_ns=int(Decimal(str(start))*1000),
                          execute_end_ns=int(Decimal(str(start))*1000)+10000, pid=1, tid=1,
                          phase="decode_path", completeness="partial_observation", excluded_from_complete_latency=True))
    model = dict(schema_version=1, rank_id=rank, trace_digest="", metadata=dict(association_rules_version=2),
                 steps=steps, events=devices, forwards=forwards, association_chains=[], flow_links=[], issues=[], missing_evidence=[])

    def add(name, start, duration, step=0, scope="main", stream=5, pid=9, task=None, task_type="AI_CORE", model_id=8):
        index = len(events)
        task = index if task is None else task
        args = {"Physic Stream Id": stream, "Task Type": task_type, "Task Id": task, "Model Id": model_id}
        event = dict(ph="X", name=name, ts=start, dur=duration, pid=pid, tid=stream, args=args)
        events.append(event)
        event_id = f"{rank}:event:{index}"
        owner = steps[step]["cpu_step_id"] if step is not None else None
        forward_id = f"{rank}:forward:{step}:{scope}" if scope is not None else None
        devices.append(dict(event_id=event_id, source_index=index, name=name, pid=pid, stream=stream,
                            start_ns=int(Decimal(str(start))*1000), end_ns=int(Decimal(str(start))*1000)+int(Decimal(str(duration))*1000),
                            cpu_step_ids=[owner] if owner else [], device_forward_ids=[forward_id] if forward_id else [],
                            association_confidence="evidence_linked" if owner else "unknown"))
        if forward_id:
            forward = next((r for r in forwards if r["device_forward_id"] == forward_id), None)
            if forward is None:
                role = {"main": "main_candidate", "draft": "draft_mtp_candidate"}.get(scope, scope)
                forward = dict(device_forward_id=forward_id, role=role, role_verified=False,
                               role_evidence="fixture_explicit_membership", association_confidence="graph_membership",
                               cpu_step_ids=[owner] if owner else [], member_event_ids=[], member_indices=[], completeness="partial_observation")
                forwards.append(forward)
            forward["member_event_ids"].append(event_id)
            forward["member_indices"].append(index)
        kernel = dict(zip(FIELDS, [name, str(stream), str(task), str(model_id), str(start), str(duration),
                                  task_type, "2,4;4,8", "FP16;FP16", "ND;ND", "2,8", "FP16", "ND", "1.25", "N/A"]))
        kernels.append(kernel)
        return event_id

    return events, model, kernels, add


def digest(events, model):
    value = hashlib.sha256()
    for index, event in enumerate(events):
        if event.get("ph") in ("X", "s", "f", "t"):
            value.update(json.dumps([index, event], sort_keys=True, default=str, separators=(",", ":")).encode())
    model["trace_digest"] = value.hexdigest()


def estimate(raw):
    duration = float(raw["Duration(us)"])
    return dict(flops=duration*100, compute_dtype="FP16", peak_tflops=1,
                normalized_compute_ns=duration*100, logical_read_bytes=duration*10, logical_write_bytes=duration*5,
                formula_id="test.explicit", status="estimated_supported_subset", reasons=[], evidence=["fixture_formula"])


def view(report, selection="overview", scope="model"):
    return next(row for row in report["views"] if row["selection"] == selection and row["scope"] == scope)


class WorkloadDataTests(unittest.TestCase):
    def test_communication_heatmap_uses_selected_kernel_time_and_classification(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add('MoeDistributeDispatchV3', 0, 80)
        add('MAT', 100, 20, step=1)
        add('MoeDistributeDispatchV3', 120, 10, step=1)
        add('MoeDistributeCombineV3', 130, 10, step=1, scope='draft')
        add('MAT', 200, 50, step=2)
        add('MoeDistributeDispatchV3', 250, 10, step=2)
        report = self.build(events, model, kernels)
        def communication(scope='model', selection='overview'):
            return {op['name']: op['resource_ratios']['communication']
                    for op in view(report, selection=selection, scope=scope)['operators']}
        ratios = communication()
        self.assertEqual(ratios['MoeDistributeDispatchV3']['value'], 20)
        self.assertEqual(ratios['MoeDistributeCombineV3']['value'], 10)
        self.assertEqual(ratios['MoeDistributeDispatchV3']['denominator']['value'], 100000)
        self.assertIsNone(ratios['MAT']['value'])
        self.assertEqual(ratios['MAT']['status'], 'not_applicable')
        self.assertAlmostEqual(communication('main')['MoeDistributeDispatchV3']['value'], 100 * 20 / 90)
        self.assertEqual(communication('draft')['MoeDistributeCombineV3']['value'], 100)
        self.assertEqual(communication(selection='rank7:execute:001')['MoeDistributeDispatchV3']['value'], 25)
        self.assertEqual(refresh_resource_ratios(deepcopy(report)), report)

    def test_heatmap_ratios_weight_duration_and_take_mte_max_before_aggregation(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add('MAT', 0, 5)
        add('MAT', 100, 10, step=1)
        add('MAT', 200, 30, step=2)
        kernels[0].update(aic_mac_ratio='1', aiv_vec_ratio='1')
        kernels[1].update(aic_mac_ratio='0.2', aiv_vec_ratio='0',
                          aic_mte2_ratio='0.8', aiv_mte3_ratio='0.1')
        kernels[2].update(aic_mac_ratio='0.6', aiv_vec_ratio='0.4',
                          aic_mte2_ratio='0.1', aiv_mte3_ratio='0.4')
        report = self.build(events, model, kernels)
        ratios = view(report)['operators'][0]['resource_ratios']
        self.assertAlmostEqual(ratios['cube']['value'], 50)
        self.assertAlmostEqual(ratios['vector']['value'], 30)
        self.assertAlmostEqual(ratios['hbm']['value'], 50)
        self.assertIsNone(ratios['communication']['value'])
        self.assertEqual(ratios['cube']['denominator']['value'], 40000)
        self.assertEqual(ratios['cube']['coverage']['covered_count'], 2)
        self.assertEqual(view(report, scope='draft')['operators'], [])
        refreshed = refresh_resource_ratios(deepcopy(report))
        self.assertEqual(refreshed, report)

    def test_heatmap_invalid_and_missing_ratios_do_not_become_zero(self):
        events, model, kernels, add = fixture((0, 100))
        for i, value in enumerate(('0', 'N/A', 'nan', 'Infinity', '-0.1', '1.1', '')):
            add('MAT', 100 + i * 10, 5, step=1)
            kernels[-1]['aic_mac_ratio'] = value
        report = self.build(events, model, kernels)
        ratios = view(report)['operators'][0]['resource_ratios']
        self.assertEqual(ratios['cube']['value'], 0)
        self.assertEqual(ratios['cube']['coverage']['covered_count'], 1)
        self.assertEqual(ratios['cube']['coverage']['missing_count'], 6)
        self.assertEqual(ratios['cube']['denominator']['value'], 5000)
        for kind in ('vector', 'hbm', 'communication'):
            self.assertIsNone(ratios[kind]['value'])

    def build(self, events, model, kernels, estimator=estimate, config=None):
        digest(events, model)
        with scratch_directory() as directory:
            path = Path(directory) / "kernel_details.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(kernels)
            return build_report(events, model, path, hardware=HARDWARE, estimator=estimator, communication_config=config)

    def test_gap_metrics_separate_internal_union_and_positive_separation(self):
        events, model, kernels, add = fixture((0, 100, 200, 300, 400, 500))
        add('FIRST', 0, 1)
        add('FIRST draft', 90, 1, scope='draft')
        add('main A', 100, 10, step=1)
        add('main overlap', 105, 10, step=1, stream=6)
        add('main B', 120, 5, step=1)
        add('draft A', 135, 5, step=1, scope='draft')
        add('draft B', 145, 5, step=1, scope='draft')
        add('overlapping main', 200, 20, step=2)
        add('overlapping draft', 210, 20, step=2, scope='draft')
        add('missing draft', 300, 10, step=3)
        add('clock main', 400, 10, step=4)
        add('clock draft', 420, 10, step=4, scope='draft', pid=10)
        add('unknown clock', 500, 10, step=5, pid=None)
        report = self.build(events, model, kernels)
        metrics = view(report)['metrics']
        expected = {'main_to_draft_gap_ns': (5000, 2),
                    'main_internal_gap_ns': (1250, 4),
                    'draft_internal_gap_ns': (5000/3, 3)}
        for key, (average, count) in expected.items():
            self.assertEqual(metrics[key]['value'], average)
            self.assertEqual(metrics[key]['coverage']['eligible_step_count'], count)
            self.assertEqual(metrics[key]['coverage']['selected_step_count'], 5)
            self.assertEqual(metrics[key]['status'], 'partial')
        overlap = view(report, 'rank7:execute:002')['metrics']['main_to_draft_gap_ns']
        self.assertEqual(overlap['value'], 0)
        absent = view(report, 'rank7:execute:003')['metrics']['draft_internal_gap_ns']
        self.assertIsNone(absent['value'])
        self.assertEqual(absent['status'], 'unavailable')
        from profiling_analyze.workload_data import refresh_gap_metrics
        report['steps'][1]['scopes']['main']['gap_ns'] = 999999
        metrics['main_internal_gap_ns']['value'] = 999999
        refresh_gap_metrics(report)
        self.assertEqual(metrics['main_internal_gap_ns']['value'], 1250)
        self.assertEqual(view(report, scope='main')['metrics']['main_to_draft_gap_ns']['value'], 5000)

    def test_gap_metrics_multiple_forwards_use_role_envelopes_not_pairwise_gaps(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add('First', 0, 1)
        add('Main1', 100, 10, step=1)
        add('Draft1', 120, 10, step=1, scope='draft')
        later = add('Main2', 140, 10, step=1)
        add('Draft2', 160, 10, step=1, scope='draft')
        original = next(f for f in model['forwards'] if later in f['member_event_ids'])
        extra = deepcopy(original)
        extra['device_forward_id'] += ':second'
        index = original['member_event_ids'].index(later)
        extra['member_event_ids'] = [original['member_event_ids'].pop(index)]
        extra['member_indices'] = [original['member_indices'].pop(index)]
        model['forwards'].append(extra)
        next(e for e in model['events'] if e['event_id'] == later)['device_forward_ids'] = [extra['device_forward_id']]
        add('ReverseDraft', 200, 10, step=2, scope='draft')
        add('ReverseMain', 220, 10, step=2)
        report = self.build(events, model, kernels)
        metrics = view(report, 'rank7:execute:001')['metrics']
        self.assertEqual(metrics['main_to_draft_gap_ns']['value'], 0)
        self.assertEqual(metrics['main_internal_gap_ns']['value'], 30000)
        self.assertEqual(metrics['draft_internal_gap_ns']['value'], 30000)
        self.assertEqual(view(report, 'rank7:execute:002')['metrics']['main_to_draft_gap_ns']['value'], 0)
        self.assertIn('全部 forward', metrics['main_to_draft_gap_ns']['formula'])

    def test_gap_metrics_empty_overview_is_unavailable_not_zero(self):
        events, model, kernels, add = fixture((0,))
        add('First', 0, 1)
        report = self.build(events, model, kernels)
        for key in ('main_to_draft_gap_ns', 'main_internal_gap_ns', 'draft_internal_gap_ns'):
            metric = view(report)['metrics'][key]
            self.assertIsNone(metric['value'])
            self.assertEqual(metric['status'], 'unavailable')
            self.assertEqual(metric['coverage']['eligible_step_count'], 0)

    def test_first_chronological_not_input_order_excluded_everywhere(self):
        events, model, kernels, add = fixture((100, 0))
        first_id = add("FIRST_ONLY", 1, 900, step=1)
        add("HcomAllReduce", 1, 900, step=1, stream=6)
        main_id = add("Matmul", 110, 10, step=0)
        comm_id = add("HcomAllReduce", 110, 6, step=0, stream=6)
        draft_id = add("Draft", 140, 10, step=0, scope="draft")
        report = self.build(events, model, kernels)
        overview = view(report)
        self.assertEqual(report["metadata"]["first_step_id"], "rank7:execute:001")
        self.assertEqual(report["metadata"]["overview_step_ids"], ["rank7:execute:000"])
        self.assertEqual(overview["metrics"]["duration_ns"]["value"], 40000)
        self.assertEqual(overview["metrics"]["busy_ns"]["value"], 20000)
        self.assertEqual(overview["metrics"]["gap_ns"]["value"], 20000)
        self.assertEqual(overview["metrics"]["communication_union_ns"]["value"], 6000)
        self.assertEqual(overview["metrics"]["communication_overlap_ns"]["value"], 6000)
        self.assertEqual(overview["resources"]["estimates"]["flops"]["value"], 2600)
        self.assertAlmostEqual(overview["metrics"]["compute_estimate_pct"]["value"], 6.5)
        self.assertEqual(overview["resources"]["counters"]["aic_mac_time(us)"]["sum"], 3.75)
        metric_evidence = report["audit"]["evidence_sets"][overview["metrics"]["duration_ns"]["evidence"][0]]
        self.assertNotIn(first_id, metric_evidence)
        self.assertEqual(set(metric_evidence), {main_id, comm_id, draft_id})
        self.assertEqual({r for op in overview["operators"] for r in op["source_event_ids"]}, {main_id, comm_id, draft_id})
        self.assertEqual(overview["pareto"]["final_share_pct"], 100)
        self.assertEqual(report["steps"][1]["model_start_ns"], "110000")
        self.assertFalse(report["metadata"]["reference_report_factors_used"])
        self.assertIsNone(overview["metrics"]["mfu_pct"]["value"])

    def test_single_step_overview_and_empty_draft_are_unavailable(self):
        events, model, kernels, add = fixture((0,))
        add("Only", 20, 5)
        report = self.build(events, model, kernels)
        for scope in ("model", "main", "draft"):
            overview = view(report, scope=scope)
            self.assertEqual(overview["status"], "unavailable")
            self.assertEqual(overview["step_ids"], [])
            self.assertIsNone(overview["metrics"]["duration_ns"]["value"])
            self.assertIsNone(overview["metrics"]["logical_read_bytes"]["value"])
            self.assertEqual(overview["operators"], [])
        self.assertEqual(view(report, "rank7:execute:000", "draft")["step_ids"], ["rank7:execute:000"])
        self.assertIsNone(view(report, "rank7:execute:000", "draft")["metrics"]["communication_pct"]["value"])
        self.assertEqual(len(report["views"]), 6)

    def test_overview_sums_per_step_denominators_not_trace_union(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add("First", 0, 1)
        add("Matmul", 500, 20, step=1)
        add("HcomAllReduce", 500, 10, step=1, stream=6)
        add("Matmul", 500, 40, step=2, task=100)
        add("HcomAllReduce", 500, 20, step=2, stream=6, task=101)
        report = self.build(events, model, kernels)
        overview = view(report)
        self.assertEqual(overview["denominator_ns"], 60000)
        self.assertEqual(overview["metrics"]["duration_ns"]["value"], 30000)
        self.assertEqual(overview["metrics"]["communication_union_ns"]["value"], 30000)
        self.assertEqual(overview["metrics"]["communication_pct"]["value"], 50)
        self.assertEqual(overview["communication"]["device"]["denominator_ns"], 60000)
        self.assertEqual(overview["metrics"]["duration_ns"]["denominator"]["value"], 2)

    def test_graph_unknown_is_not_model_and_auxiliaries_separate(self):
        events, model, kernels, add = fixture((0,))
        main = add("Main", 10, 5)
        add("Memcpy", 11, 2, task_type="MEMCPY_ASYNC")
        add("EventWait", 12, 1, task_type="EVENT_WAIT")
        add("EventRecord", 13, 1, task_type="EVENT_RECORD")
        add("Unclassified", 14, 1, task_type="UNKNOWN")
        graph = add("HcomAllReduce", 30, 10, scope="graph_unknown")
        outside = add("HcPre", 60, 40, scope=None)
        report = self.build(events, model, kernels)
        selected = view(report, "rank7:execute:000")
        self.assertEqual(selected["metrics"]["duration_ns"]["value"], 5000)
        self.assertEqual([op["name"] for op in selected["operators"]], ["Main"])
        self.assertEqual({r["category"] for r in selected["auxiliary"]}, {"copy", "wait", "event_management", "unknown"})
        self.assertEqual(selected["metrics"]["communication_union_ns"]["value"], 0)
        self.assertEqual(selected["communication"]["device"]["metrics"]["communication_union_ns"]["value"], 10000)
        self.assertEqual(selected["communication"]["device"]["denominator_ns"], 90000)
        self.assertEqual(set(report["audit"]["excluded_model_event_ids"]), {graph, outside})
        self.assertEqual(len(report["audit"]["device_events"]), 7)
        self.assertFalse(selected["coverage"]["role_verified"])
        self.assertEqual(selected["operators"][0]["source_event_ids"], [main])

    def test_duration_task_model_mismatches_and_ns_tolerance(self):
        events, model, kernels, add = fixture((0,))
        add("Duration", 10, 5)
        add("Task", 20, 5)
        add("Model", 30, 5)
        good = add("Valid", Decimal("40.001"), Decimal("5.001"))
        kernels[0]["Duration(us)"] = "8"
        kernels[1]["Task ID"] = "999"
        kernels[2]["Model ID"] = "999"
        kernels[3]["Start Time(us)"] = "40.002"
        kernels[3]["Duration(us)"] = "5.002"
        report = self.build(events, model, kernels)
        self.assertEqual([r["status"] for r in report["kernels"]], ["unmatched"]*3+["matched"])
        self.assertEqual(report["kernels"][3]["source_event_id"], good)
        self.assertIn("duration_mismatch", report["kernels"][0]["reasons"])
        self.assertIn("task_id_mismatch", report["kernels"][1]["reasons"])
        self.assertIn("model_id_mismatch", report["kernels"][2]["reasons"])
        self.assertEqual(view(report, "rank7:execute:000")["operators"][0]["duration_ns"], 5002)
        json.dumps(report, allow_nan=False)

    def test_ambiguous_pid_and_duplicate_csv_never_first_match(self):
        events, model, kernels, add = fixture((0,))
        add("Same", 10, 5, pid=9, task=3)
        add("Same", 10, 5, pid=10, task=3)
        add("Duplicate", 20, 5)
        kernels.append(dict(kernels[-1]))
        report = self.build(events, model, kernels)
        self.assertEqual([r["status"] for r in report["kernels"]], ["ambiguous", "ambiguous", "duplicate", "duplicate"])
        self.assertEqual(view(report, "rank7:execute:000")["operators"], [])
        self.assertEqual(len(report["audit"]["unmatched_device_event_ids"]), 3)
        self.assertIsNone(view(report, "rank7:execute:000")["metrics"]["duration_ns"]["value"])
        self.assertEqual(report["steps"][0]["clock_status"], "multiple_device_clocks")
        self.assertEqual(len(view(report, "rank7:execute:000")["communication"]["device"]["device_partitions"]), 2)

    def test_missing_pid_and_unknown_ownership_not_reassigned(self):
        events, model, kernels, add = fixture((0,))
        add("HcPre", 10, 5, scope=None)
        add("UnknownOwner", 11, 5, step=None)
        missing = add("MissingPid", 20, 5, pid=None)
        report = self.build(events, model, kernels)
        selected = view(report, "rank7:execute:000")
        self.assertIsNone(selected["metrics"]["duration_ns"]["value"])
        self.assertEqual(report["steps"][0]["clock_status"], "missing_device_pid")
        self.assertEqual(selected["coverage"]["source_event_count"], 1)
        self.assertEqual(selected["operators"][0]["source_event_ids"], [missing])
        self.assertIsNone(selected["operators"][0]["span_ratio_pct"])

    def test_partial_missing_estimates_not_zero_and_counters_not_utilization(self):
        events, model, kernels, add = fixture((0,))
        add("KnownFlopsUnknownPeak", 10, 5)
        add("Unknown", 20, 5)
        add("MissingCSV", 30, 5)
        kernels.pop()
        kernels[1]["aic_mac_time(us)"] = "N/A"

        def partial(raw):
            result = estimate(raw)
            if raw["Name"] == "Unknown":
                for field in ("flops", "normalized_compute_ns", "logical_read_bytes", "logical_write_bytes"):
                    result[field] = None
                result.update(status="unavailable", reasons=["missing_actual_group_list"])
            else:
                result["normalized_compute_ns"] = None
                result["reasons"] = ["no_peak_for_dtype"]
            return result

        report = self.build(events, model, kernels, partial)
        selected = view(report, "rank7:execute:000")
        self.assertEqual(selected["status"], "partial")
        self.assertEqual(selected["metrics"]["duration_ns"]["value"], 25000)
        self.assertEqual(selected["resources"]["estimates"]["flops"]["value"], 500)
        self.assertIsNone(selected["metrics"]["compute_estimate_pct"]["value"])
        self.assertEqual(selected["resources"]["estimates"]["flops"]["coverage"]["covered_count"], 1)
        self.assertEqual(selected["resources"]["estimates"]["flops"]["coverage"]["missing_count"], 2)
        counter = selected["resources"]["counters"]["aic_mac_time(us)"]
        self.assertEqual((counter["sum"], counter["valid_count"], counter["missing_count"]), (1.25, 1, 1))
        self.assertEqual(counter["aggregation_semantics"], "unverified")
        self.assertNotIn("utilization_pct", counter)
        self.assertIn("missing_actual_group_list", selected["resources"]["estimates"]["unknown_reasons"])

    def test_nonempty_scope_without_eligible_estimates_has_null_resource_headers(self):
        events, model, kernels, add = fixture((0, 100))
        add("First", 10, 5)
        add("Unsupported", 110, 5, step=1)

        def unsupported(raw):
            return dict(flops=None, compute_dtype=None, peak_tflops=None, normalized_compute_ns=None,
                        logical_read_bytes=None, logical_write_bytes=None, formula_id="unsupported",
                        status="unavailable", reasons=["unsupported_operator"], evidence=[])

        report = self.build(events, model, kernels, unsupported)
        selected = view(report)
        self.assertEqual(selected["metrics"]["duration_ns"]["value"], 5000)
        self.assertEqual(len(selected["operators"]), 1)
        for key in ("compute_estimate_pct", "logical_read_bytes", "logical_write_bytes",
                    "logical_bandwidth_bytes_s", "logical_bandwidth_pct"):
            self.assertIsNone(selected["metrics"][key]["value"])
            self.assertEqual(selected["metrics"][key]["status"], "unavailable")
        self.assertIsNone(selected["resources"]["estimates"]["flops"]["value"])
        self.assertEqual(selected["resources"]["estimates"]["flops"]["coverage"]["covered_count"], 0)
        self.assertEqual(selected["resources"]["estimates"]["unknown_reasons"], {"unsupported_operator": 1})
        self.assertEqual(selected["resources"]["counters"]["aic_mac_time(us)"]["sum"], 1.25)
        self.assertEqual(report["metadata"]["trace_digest"], model["trace_digest"])

    def test_evidence_catalog_resolves_ids_and_native_values_exist_once(self):
        events, model, kernels, add = fixture((0, 100))
        add("First", 10, 5)
        selected_id = add("Matmul", 110, 5, step=1)
        fingerprint = dict(path="source.py", sha256="a"*64, confirmed=True)

        def with_source(raw):
            result = estimate(raw)
            result["evidence"] = [deepcopy(fingerprint), "formula_contract"]
            return result

        report = self.build(events, model, kernels, with_source)
        selected = view(report)
        refs = selected["metrics"]["duration_ns"]["evidence"]
        self.assertEqual(len(refs), 1)
        self.assertEqual(report["audit"]["evidence_sets"][refs[0]], [selected_id])
        self.assertEqual(len(report["audit"]["estimator_sources"]), 1)
        source_key = next(iter(report["audit"]["estimator_sources"]))
        self.assertEqual(report["audit"]["estimator_sources"][source_key], fingerprint)
        self.assertEqual(report["kernels"][1]["estimates"]["evidence"][0], source_key)
        counter = selected["resources"]["counters"]["aic_mac_time(us)"]
        self.assertNotIn("values", counter)
        kernel_ref = counter["metric"]["evidence"][0]
        self.assertEqual(report["audit"]["evidence_sets"][kernel_ref], ["kernel:1"])
        self.assertEqual(report["kernels"][1]["raw"]["aic_mac_time(us)"], "1.25")
        self.assertNotIn("aic_mac_time(us)", report["kernels"][1]["perf"])
        self.assertEqual(report["kernels"][1]["perf"]["raw_ref"], "kernel:1")
        self.assertIn("aic_mac_time(us)", report["audit"]["native_counter_fields"])

    def test_copy_apis_separate_without_reclassifying_plain_cast_or_fill(self):
        events, model, kernels, add = fixture((0,))
        add("aclnnInplaceCopy_CastAiCore_Cast", 10, 5)
        add("aclnnInplaceCopy_TensorMove", 15, 5)
        add("aclnnCopy_TensorMove", 20, 5)
        add("aclnnCast_CastAiCore_Cast", 25, 5)
        add("aclnnInplaceFillScalar_Fill", 30, 5)
        report = self.build(events, model, kernels)
        selected = view(report, "rank7:execute:000")
        self.assertEqual({row["name"] for row in selected["operators"]}, {"aclnnCast_CastAiCore_Cast", "aclnnInplaceFillScalar_Fill"})
        self.assertEqual(len(selected["auxiliary"]), 3)
        self.assertEqual({row["category"] for row in selected["auxiliary"]}, {"copy"})
        self.assertEqual(sum(row["duration_ns"] for row in selected["auxiliary"]), 15000)
        self.assertEqual(selected["communication"]["model"]["metrics"]["compute_union_ns"]["value"], 25000,
                         "Legacy communication rules are independent of report operator-kind ranking")

    def test_canonical_main_draft_gap_and_overlap_require_same_clock(self):
        for draft_start, draft_duration, draft_pid, gap, overlap in (
                (30, 5, 9, 10000, 0), (15, 10, 9, -5000, 5000),
                (12, 3, 9, -8000, 3000), (30, 5, 10, None, None)):
            with self.subTest(draft_start=draft_start, draft_pid=draft_pid):
                events, model, kernels, add = fixture((0,))
                main_id = add("Main", 10, 10)
                draft_id = add("Draft", draft_start, draft_duration, scope="draft", pid=draft_pid)
                report = self.build(events, model, kernels)
                step = report["steps"][0]
                self.assertEqual(step["main_to_draft_signed_gap_ns"], gap)
                self.assertEqual(step["main_to_draft_gap_ns"], max(0, gap) if gap is not None else None)
                self.assertEqual(step["main_draft_overlap_ns"], overlap)
                self.assertEqual(step["main_to_draft_gap_evidence"], [main_id, draft_id] if gap is not None else [])

    def test_name_signature_grouping_full_pareto_no_double_multiply(self):
        events, model, kernels, add = fixture((0,))
        add("Matmul", 10, 5)
        add("Matmul", 15, 5)
        add("Matmul", 10, 8, stream=6)
        kernels[-1]["Input Shapes"] = "4,8;8,16"
        report = self.build(events, model, kernels)
        selected = view(report, "rank7:execute:000")
        op = selected["operators"][0]
        self.assertEqual((op["count"], op["duration_ns"], len(op["signatures"])), (3, 18000, 2))
        self.assertEqual(op["kernel_share_pct"], 100)
        self.assertEqual(op["span_ratio_pct"], 180)
        self.assertEqual(sum(row["estimates"]["flops"]["value"] for row in op["signatures"]), 1800)
        self.assertEqual(selected["resources"]["estimates"]["flops"]["value"], 1800)
        self.assertEqual(op["counters"]["aic_mac_time(us)"]["sum"], 3.75)
        self.assertEqual({row["stream_id"] for row in op["signatures"]}, {"5", "6"})

    def test_custom_rules_exclusion_not_reclassified_compute(self):
        events, model, kernels, add = fixture((0,))
        add("Matmul", 10, 10)
        add("HcomAllReduce", 10, 10, stream=6)
        config = dict(schema_version=1, base_profile="ascend_default", include_categories=["device_copy_unknown"],
                      rules=[dict(id="custom", category="device_copy_unknown", domain="device", match=dict(op="exact", value="Matmul"))])
        report = self.build(events, model, kernels, config=config)
        selected = view(report, "rank7:execute:000")
        self.assertEqual(selected["operators"], [])
        self.assertEqual(selected["metrics"]["communication_union_ns"]["value"], 10000)
        self.assertEqual(selected["metrics"]["communication_overlap_ns"]["value"], 0)
        self.assertEqual(selected["communication"]["model"]["metrics"]["compute_union_ns"]["value"], 0)

    def test_host_output_auxiliary_same_pid_only_and_no_input_mutation(self):
        events, model, kernels, add = fixture((0, 100))
        add("Main", 10, 5)
        add("Main", 110, 5, step=1)
        for ordinal, pid in ((0, 1), (1, 2)):
            index = len(events)
            events.append(dict(ph="X", name="get_output", ts=ordinal*100+20, dur=5, pid=pid, tid=3))
            model["steps"][ordinal].update(output_end_ns=(ordinal*100+25)*1000,
                output_event_id=f"rank7:event:{index}", output_association="event_object_epoch_plus_runner_state_inferred")
        digest(events, model)
        before_events, before_model, before_kernels = deepcopy(events), deepcopy(model), deepcopy(kernels)

        def mutating_estimator(raw):
            result = estimate(raw)
            raw["Name"] = "MUTATED"
            return result

        report = self.build(events, model, kernels, mutating_estimator)
        self.assertEqual((events, model, kernels), (before_events, before_model, before_kernels))
        self.assertEqual(report["steps"][0]["host_duration_ns"], 25000)
        self.assertIsNone(report["steps"][1]["host_duration_ns"])
        self.assertIsNone(view(report)["metrics"]["host_duration_ns"]["value"])
        self.assertNotEqual(report["kernels"][0]["raw"]["Name"], "MUTATED")
        self.assertEqual(report["hardware"], HARDWARE)

    def test_conflicting_forward_membership_excluded_without_role_upgrade(self):
        events, model, kernels, add = fixture((0, 100))
        add("Main", 10, 5)
        model["forwards"][0]["association_confidence"] = "conflict"
        model["forwards"][0]["role_verified"] = True
        report = self.build(events, model, kernels)
        self.assertIsNone(view(report, "rank7:execute:000")["metrics"]["duration_ns"]["value"])
        self.assertEqual(report["kernels"][0]["reasons"], ["conflicting_forward_membership"])

    def test_large_absolute_timestamps_and_raw_counter_decimal_json(self):
        base = Decimal("1750000000000000.123")
        events, model, kernels, add = fixture((base,))
        add("Tiny", base+Decimal("1.001"), Decimal("0.007"))
        report = self.build(events, model, kernels)
        self.assertEqual(report["steps"][0]["model_span_ns"], 7)
        self.assertEqual(report["steps"][0]["model_start_ns"], "1750000000000001124")
        self.assertEqual(report["kernels"][0]["duration_ns"], 7)
        raw = report["audit"]["device_events"][0]["raw"]
        self.assertEqual(raw["ts"], "1750000000000001.124")
        self.assertEqual(raw["dur"], "0.007")
        self.assertEqual(Decimal(raw["ts"])*1000, report["audit"]["device_events"][0]["start_ns"])
        json.dumps(report, allow_nan=False)

    def test_fused_communication_counted_once_and_not_independent_compute(self):
        events, model, kernels, add = fixture((0,))
        add("MoeDistributeDispatch", 10, 10)
        add("Matmul", 15, 3, stream=6)
        report = self.build(events, model, kernels)
        selected = view(report, "rank7:execute:000")
        self.assertEqual(sum(row["count"] for row in selected["operators"]), 2)
        self.assertEqual(selected["metrics"]["communication_union_ns"]["value"], 10000)
        self.assertEqual(selected["metrics"]["communication_overlap_ns"]["value"], 3000)
        self.assertEqual(selected["communication"]["model"]["metrics"]["compute_union_ns"]["value"], 3000)

    def test_invalid_clocks_keep_known_amounts_but_no_resource_ratio(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add("First", 10, 5)
        add("Valid", 110, 5, step=1)
        add("MissingClock", 210, 5, step=2, pid=None)
        report = self.build(events, model, kernels)
        selected = view(report)
        self.assertEqual(selected["status"], "partial")
        self.assertEqual(selected["resources"]["estimates"]["flops"]["value"], 1000)
        self.assertEqual(selected["metrics"]["logical_read_bytes"]["value"], 100)
        self.assertIsNone(selected["metrics"]["compute_estimate_pct"]["value"])
        self.assertIsNone(selected["metrics"]["logical_bandwidth_bytes_s"]["value"])
        self.assertEqual(selected["coverage"]["excluded_step_reasons"], {"rank7:execute:002": "missing_device_pid"})

    def test_validates_canonical_identity_and_digest(self):
        events, model, kernels, add = fixture((0,))
        add("Main", 10, 5)
        model["events"][0]["event_id"] = "made-up-id"
        with self.assertRaisesRegex(ValueError, "conflicting_source_event_identity"):
            self.build(events, model, kernels)


if __name__ == "__main__":
    unittest.main()
