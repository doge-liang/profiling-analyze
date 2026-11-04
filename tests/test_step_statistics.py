import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

from profiling_analyze.attribution import build_associations, export_associations
from profiling_analyze.communication import analyze
from profiling_analyze.stages import IDENTITY_FIELDS, export_top20, write_csv
from profiling_analyze.step_statistics import export_step_communication, export_step_top
from tests.support import scratch_directory


def execute(start=0, duration=10, tid=1):
    return dict(ph="X", name="model_runner_v1.py(1): execute_model", ts=start, dur=duration, pid=1, tid=tid)


def device(name, start, duration, stream=5, pid=9, task=1, graph=None):
    args = {"Physic Stream Id": stream, "Task Type": "AI_CORE", "Task Id": task}
    if graph is not None:
        args.update({"Model Id": 8, "connection_id": graph})
    return dict(ph="X", name=name, ts=start, dur=duration, pid=pid, tid=stream, args=args)


def flow(start, target, ident):
    return [dict(ph="s", cat="async_npu", name="torch_to_npu", pid=1, tid=1, ts=start, id=ident),
            dict(ph="f", cat="async_npu", name="torch_to_npu", pid=target["pid"], tid=target["tid"], ts=target["ts"], id=ident)]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def communication_fixture():
    first = device("HcomAllGather", 25, 20)
    compute = device("Matmul", 30, 10, stream=6)
    second = device("HcomAllReduce", 12, 3, stream=7)
    unknown = device("HcomAllGather", 34, 4, stream=8)
    events = [execute(), execute(11, 10), first, compute, second, unknown]
    events += flow(1, first, 1) + flow(2, compute, 2) + flow(12, second, 3)
    events += [dict(ph="X", name="gloo:all_reduce", pid=1, tid=1, ts=3, dur=6, cat="cpu_op"),
               dict(ph="X", name="gloo:all_reduce", pid=1, tid=1, ts=9, dur=5, cat="cpu_op")]
    return events, build_associations(events, "rank0")


def top_fixture(directory):
    first = device("HcPre", 25, 20, graph=7)
    second = device("Matmul", 30, 10, task=2, graph=7)
    outside = device("HcomAllGather", 70, 7, stream=9)
    events = [execute(), execute(11, 10), first, second, outside]
    events += flow(1, first, 1) + flow(2, second, 2) + flow(3, outside, 3)
    model = build_associations(events, "rank0")
    export_associations(model, directory)
    rows = []
    for index, source in enumerate(model["events"][:2]):
        row = dict.fromkeys(IDENTITY_FIELDS, "")
        row.update(forward_id="main_000", stage_id=f"stage{index}", model="main", layer_id="0", layer_type="HCA",
                   stage="attention" if index == 0 else "moe", stage_wall_time_us="30", association="forward_member",
                   kernel_id=str(index), name=source["name"], stream_id=str(source["stream"]), duration_us=str((source["end_ns"]-source["start_ns"])/1000),
                   start_us=str(source["start_ns"]/1000), end_us=str(source["end_ns"]/1000), input_shapes="1,4", input_dtypes="FP16",
                   output_shapes="1,4", output_dtypes="FP16", input_formats="ND", output_formats="ND", accelerator_core="AI_CORE",
                   aic_mac_ratio="0.5", cpu_step_ids=";".join(source["cpu_step_ids"]),
                   source_event_id=source["event_id"], device_forward_id=source["device_forward_ids"][0], causal_association="evidence_linked")
        rows.append(row)
    rows.append(dict(rows[0], stage="moe", stage_id="stage1", compute_step="different_stage_label"))
    write_top_rows(directory, rows)
    (directory / "analysis_metadata.json").write_text(json.dumps(dict(trace_digest=model["trace_digest"], timestamp_origin_us="0")), encoding="utf-8")
    return model, rows


def write_top_rows(directory, rows):
    write_csv(directory / "stage_operators.csv", rows, list(rows[0]))
    stage_rows = [dict(forward_id="main_000", model="main", layer_type="HCA", stage=stage, layer_id="0") for stage in ("attention", "moe")]
    write_csv(directory / "stages.csv", stage_rows, list(stage_rows[0]))


class StepCommunicationTests(unittest.TestCase):
    def test_async_reordered_steps_full_events_host_separate_and_unknown_audit(self):
        events, model = communication_fixture()
        with scratch_directory() as folder:
            directory = Path(folder)
            metadata = export_step_communication(directory, events, model)
            result = json.loads((directory / "step_communication_details.json").read_text(encoding="utf-8"))
            first = next(r for r in result["summaries"] if r["cpu_step_id"] == "rank0:execute:000" and r["clock_domain"] == "device")
            self.assertEqual(first["start_ns"], 25000)
            self.assertEqual(first["end_ns"], 45000)
            self.assertEqual(first["denominator_us"], 20)
            self.assertEqual(first["communication_sum_us"], 20)
            self.assertEqual(first["communication_union_us"], 20)
            self.assertEqual(first["overlap_us"], 10)
            self.assertEqual(first["communication_only_us"], 10)
            self.assertEqual(first["compute_only_us"], 0)
            self.assertEqual(sum(first[key + "_us"] for key in ("communication_only", "overlap", "compute_only", "other")), first["denominator_us"])
            second = next(r for r in result["summaries"] if r["cpu_step_id"] == "rank0:execute:001" and r["clock_domain"] == "device")
            self.assertLess(second["start_ns"], first["start_ns"], "device chronology is not FIFO CPU chronology")
            all_steps = next(r for r in result["summaries"] if r["cpu_step_id"] == "ALL_UNIQUE_STEPS" and r["clock_domain"] == "device")
            self.assertEqual(all_steps["denominator_us"], 23)
            self.assertEqual(all_steps["communication_sum_us"], 23)
            self.assertEqual(all_steps["unique_event_count"], 3)
            host = next(r for r in result["summaries"] if r["cpu_step_id"] == "rank0:execute:000" and r["clock_domain"] == "host")
            self.assertEqual(host["communication_sum_us"], 6)
            self.assertEqual(host["association_confidences"], ["inferred"])
            self.assertIsNone(host["denominator_us"])
            self.assertNotIn("overlap_us", host)
            excluded = [r for r in result["events"] if not r["included_in_unique_aggregate"]]
            self.assertEqual(len(excluded), 2)
            self.assertEqual({r["category"] for r in excluded}, {"device_collective", "host_gloo"})
            self.assertEqual(metadata["validation"]["included_unique_event_count"], 4)
            self.assertEqual(metadata["validation"]["excluded_unique_event_count"], 2)
            self.assertEqual(metadata["validation"]["included_duration_sum_us"], 39)
            self.assertIn("未观测", (directory / "step_communication_report.html").read_text(encoding="utf-8"))

    def test_custom_includes_excluded_category_is_not_compute(self):
        events, model = communication_fixture()
        config = dict(schema_version=1, base_profile="ascend_default", include_categories=["device_copy_unknown"], rules=[
            dict(id="custom", category="device_copy_unknown", domain="device", match=dict(op="exact", value="Matmul"))])
        with scratch_directory() as folder:
            directory = Path(folder)
            metadata = export_step_communication(directory, events, model, config)
            result = json.loads((directory / "step_communication_details.json").read_text(encoding="utf-8"))
            row = next(r for r in result["summaries"] if r["cpu_step_id"] == "rank0:execute:000" and r["clock_domain"] == "device")
            self.assertEqual(row["communication_union_us"], 10)
            self.assertEqual(row["device_collective_union_us"], 20)
            self.assertEqual(row["compute_only_us"], 0)
            self.assertEqual(row["overlap_us"], 0)
            self.assertEqual(row["other_us"], 10)
            self.assertEqual(metadata["rule_hit_counts"]["custom"], 1)
            excluded = next(r for r in result["events"] if r["source_event_id"] == "rank0:event:2")
            self.assertFalse(excluded["included_in_related"])
            self.assertEqual(excluded["category"], "device_collective")
            self.assertEqual(excluded["classification_exclusion_reason"], "category_not_included")

    def test_device_clocks_are_not_unioned_or_overlapped(self):
        first = device("HcomAllGather", 20, 10)
        second = device("Matmul", 20, 10, pid=10)
        events = [execute(), first, second] + flow(1, first, 1) + flow(2, second, 2)
        with scratch_directory() as folder:
            directory = Path(folder)
            export_step_communication(directory, events, build_associations(events))
            rows = read_csv(directory / "step_communication_summary.csv")
            device_rows = [r for r in rows if r["cpu_step_id"] == "local:execute:000" and r["clock_domain"] == "device"]
            self.assertEqual(len(device_rows), 2)
            self.assertTrue(all(float(r["overlap_us"]) == 0 for r in device_rows))
            self.assertEqual({r["clock_id"] for r in device_rows}, {"local:device:pid:9", "local:device:pid:10"})

    def test_explicit_device_ids_separate_clocks_and_observed_zero(self):
        first = device("HcomAllGather", 20, 10)
        second = device("Matmul", 20, 10, stream=6)
        first["args"]["Device Id"] = 0
        second["args"]["Device Id"] = 1
        events = [execute(), first, second] + flow(1, first, 1) + flow(2, second, 2)
        with scratch_directory() as folder:
            directory = Path(folder)
            export_step_communication(directory, events, build_associations(events))
            rows = read_csv(directory / "step_communication_summary.csv")
            device_rows = [r for r in rows if r["cpu_step_id"] == "local:execute:000" and r["clock_domain"] == "device"]
            self.assertEqual(len(device_rows), 2)
            compute = next(r for r in device_rows if r["clock_id"].endswith(":device:1"))
            self.assertEqual(float(compute["communication_union_us"]), 0)
            self.assertEqual(float(compute["communication_union_pct"]), 0)
            self.assertEqual(float(compute["compute_only_us"]), 10)
            self.assertTrue(all(float(r["overlap_us"]) == 0 for r in device_rows))

    def test_no_fifo_missing_output_still_exports_canonical_without_explicit_model(self):
        events, _ = communication_fixture()
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            directory = Path(folder)
            analyze(directory, directory, events=events)
            metadata = json.loads((directory / "communication_metadata.json").read_text())
            self.assertEqual(metadata["legacy_fifo_status"], "unavailable")
            rows = read_csv(directory / "step_communication_summary.csv")
            first = next(r for r in rows if r["cpu_step_id"] == "local:execute:000" and r["clock_domain"] == "device")
            self.assertEqual(float(first["communication_sum_us"]), 20)
            self.assertIn("missing_output", first["output_status"])
            self.assertIn("step_communication_report.html", (directory / "communication_report.html").read_text(encoding="utf-8"))

    def test_shared_conflict_unknown_not_uniquely_included_and_empty_is_missing(self):
        first = device("HcomAllGather", 25, 10)
        events = [execute(), execute(11, 10), first] + flow(1, first, 1) + flow(12, first, 2)
        with scratch_directory() as folder:
            directory = Path(folder)
            export_step_communication(directory, events, build_associations(events))
            result = json.loads((directory / "step_communication_details.json").read_text(encoding="utf-8"))
            self.assertFalse(result["events"][0]["included_in_unique_aggregate"])
            self.assertEqual(result["events"][0]["category"], "device_collective")
            self.assertTrue(all(r["denominator_us"] is None for r in result["summaries"]))
            metadata = export_step_communication(directory, [], build_associations([]))
            self.assertEqual(metadata["validation"]["step_count"], 0)
            result = json.loads((directory / "step_communication_details.json").read_text(encoding="utf-8"))
            self.assertTrue(all(r["communication_sum_us"] is None for r in result["summaries"]))

    def test_malformed_and_conflicting_artifact_fails_closed(self):
        events, original = communication_fixture()
        variants = [None, {}, dict(original, schema_version=99), dict(original, metadata=None)]
        model = deepcopy(original)
        model["events"].append(deepcopy(model["events"][0]))
        variants.append(model)
        model = deepcopy(original)
        model["events"][0]["cpu_step_ids"] = ["invented:step"]
        variants.append(model)
        model = deepcopy(original)
        model["events"][0]["start_ns"] += 1000
        variants.append(model)
        model = deepcopy(original)
        model["metadata"]["association_rules_version"] = 1
        variants.append(model)
        with scratch_directory() as folder:
            for model in variants:
                with self.subTest(model=str(model)[:50]):
                    metadata = export_step_communication(Path(folder), events, model)
                    self.assertEqual(metadata["status"], "unavailable")
                    self.assertFalse(metadata["validation"]["passed"])
                    self.assertEqual(read_csv(Path(folder) / "step_communication_summary.csv"), [])

    def test_all_step_spans_union_not_sum_or_global_minmax(self):
        first = device("HcomAllGather", 25, 20)
        second = device("Matmul", 30, 20, stream=6)
        events = [execute(), execute(11, 10), first, second] + flow(1, first, 1) + flow(12, second, 2)
        with scratch_directory() as folder:
            directory = Path(folder)
            export_step_communication(directory, events, build_associations(events))
            rows = read_csv(directory / "step_communication_summary.csv")
            all_steps = next(r for r in rows if r["cpu_step_id"] == "ALL_UNIQUE_STEPS" and r["clock_domain"] == "device")
            self.assertEqual(float(all_steps["denominator_us"]), 25)
            self.assertEqual(float(all_steps["overlap_us"]), 15)
            self.assertEqual(float(all_steps["cumulative_event_duration_us"]), 40)


class StepTopTests(unittest.TestCase):
    def test_duplicate_stage_rows_do_not_change_kernel_denominator(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            model, _ = top_fixture(root)
            output = root / "out"
            export_top20(root, output)
            rows = read_csv(output / "step_operator_summary.csv")
            first = next(r for r in rows if r["cpu_step_id"] == "rank0:execute:000" and r["model_scope"] == "main")
            self.assertEqual(first["unique_kernel_count"], "2")
            self.assertEqual(float(first["denominator_us"]), 30)
            top = [r for r in read_csv(output / "step_operator_top20.csv") if r["cpu_step_id"] == first["cpu_step_id"] and r["model_scope"] == "main"]
            self.assertEqual(len(top), 2)
            self.assertAlmostEqual(sum(float(r["kernel_time_share_pct"]) for r in top), 100)
            self.assertEqual([float(r["total_duration_us"]) for r in top], [20, 10])
            metadata = json.loads((output / "step_operator_metadata.json").read_text())
            self.assertEqual(metadata["validation"]["included_unique_kernel_count"], 2)
            self.assertEqual(metadata["validation"]["duplicate_forward_member_stage_rows"], 1)
            self.assertEqual(metadata["validation"]["excluded_duration_sum_us"], 7)
            self.assertEqual(metadata["validation"]["missing_signature_event_count"], 1)
            self.assertEqual(json.loads((output / "step_attribution.json").read_text()), model)
            self.assertTrue((output / "forward_top20.csv").is_file())
            page = (output / "step_operator_report.html").read_text(encoding="utf-8")
            self.assertIn('lang="zh-CN"', page)
            self.assertIn('data-step="rank0:execute:000"', page)
            self.assertIn('value="draft"', page)

    def test_forged_csv_step_and_conflicting_kernel_identity_excluded(self):
        changes = (("cpu_step_ids", "rank0:execute:001", "csv_cpu_step_ids_do_not_match_artifact"),
                   ("kernel_id", "1", "conflicting_kernel_id_source_event_id"),
                   ("device_forward_id", "fake", "invalid_canonical_forward_membership"),
                   ("duration_us", "999", "kernel_duration_mismatch"),
                   ("input_shapes", "1,999", "duplicate_kernel_signature_conflict"),
                   ("start_us", "999", "kernel_timestamp_mismatch"))
        with scratch_directory() as folder:
            root = Path(folder)
            _, rows = top_fixture(root)
            for field, value, expected in changes:
                with self.subTest(field=field):
                    altered = deepcopy(rows)
                    altered[0][field] = value
                    write_top_rows(root, altered)
                    metadata = export_step_top(root)
                    self.assertEqual(metadata["status"], "available")
                    self.assertIn(expected, metadata["validation"]["excluded_reasons"])
                    self.assertLess(metadata["validation"]["included_unique_kernel_count"], 2)
                    details = read_csv(root / "step_operator_details.csv")
                    source = next(r for r in details if r["source_event_id"] == "rank0:event:2")
                    self.assertEqual(source["included_in_unique_aggregate"], "False")

    def test_legacy_input_still_exports_legacy_and_unavailable_canonical(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            _, rows = top_fixture(root)
            (root / "step_attribution.json").unlink()
            for row in rows:
                for key in ("source_event_id", "device_forward_id", "cpu_step_ids"):
                    row.pop(key)
            write_top_rows(root, rows)
            export_top20(root)
            self.assertTrue(read_csv(root / "forward_top20.csv"))
            self.assertEqual(read_csv(root / "step_operator_top20.csv"), [])
            metadata = json.loads((root / "step_operator_metadata.json").read_text())
            self.assertEqual(metadata["status"], "unavailable")
            self.assertEqual(metadata["unavailable_reason"], "missing_step_attribution_artifact_legacy_input")

    def test_bad_artifact_and_unknown_source_diagnostics(self):
        with scratch_directory() as folder:
            root = Path(folder)
            model, rows = top_fixture(root)
            rows.append(dict(rows[0], source_event_id="forged:event:999", kernel_id="99"))
            write_top_rows(root, rows)
            metadata = export_step_top(root)
            self.assertEqual(metadata["validation"]["excluded_reasons"]["stage_source_event_not_in_artifact"], 1)
            (root / "step_attribution.json").write_text("{bad", encoding="utf-8")
            metadata = export_step_top(root)
            self.assertEqual(metadata["status"], "unavailable")
            self.assertFalse(read_csv(root / "step_operator_top20.csv"))
            model["events"][1]["source_index"] = model["events"][0]["source_index"]
            (root / "step_attribution.json").write_text(json.dumps(model))
            self.assertEqual(export_step_top(root)["status"], "unavailable")

    def test_empty_and_temporal_only_inputs_have_missing_not_zero_denominator(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            _, rows = top_fixture(root)
            write_csv(root / "stage_operators.csv", [], list(rows[0]))
            export_top20(root)
            metadata = json.loads((root / "step_operator_metadata.json").read_text())
            self.assertEqual(metadata["validation"]["included_unique_kernel_count"], 0)
            self.assertTrue(all(row["denominator_us"] == "" for row in read_csv(root / "step_operator_summary.csv")))
            self.assertEqual(read_csv(root / "forward_top20.csv"), [])
            rows = [dict(row, association="temporal_only") for row in rows]
            write_top_rows(root, rows)
            self.assertEqual(export_step_top(root)["validation"]["included_unique_kernel_count"], 0)

    def test_model_scope_comes_from_artifact_not_csv_alias(self):
        with scratch_directory() as folder:
            root = Path(folder)
            model, rows = top_fixture(root)
            for role, scope in (("main_candidate", "main"), ("draft_mtp_candidate", "draft"), ("graph_unknown", "other")):
                with self.subTest(scope=scope):
                    model["forwards"][0]["role"] = role
                    export_associations(model, root)
                    export_step_top(root)
                    output = read_csv(root / "step_operator_top20.csv")
                    self.assertEqual({r["model_scope"] for r in output}, {scope, "all"})
                    self.assertTrue(all(float(r["denominator_us"]) == 30 for r in output))

    def test_top20_limit_and_all_signature_export(self):
        with scratch_directory() as folder:
            root = Path(folder)
            devices = [device("HcPre" if i == 0 else "Matmul", 30+i*2, 1, graph=7, task=i+1) for i in range(25)]
            events = [execute(duration=28), *devices]
            for index, event in enumerate(devices):
                events += flow(index+1, event, index+1)
            model = build_associations(events, "rank0")
            export_associations(model, root)
            rows = []
            for index, source in enumerate(model["events"]):
                row = dict.fromkeys(IDENTITY_FIELDS, "")
                row.update(kernel_id=str(index), source_event_id=source["event_id"], device_forward_id=source["device_forward_ids"][0],
                           cpu_step_ids=source["cpu_step_ids"][0], association="forward_member", duration_us="1", name=source["name"],
                           stream_id=str(source["stream"]), input_shapes=str(index), input_dtypes="FP16", output_shapes="1", output_dtypes="FP16",
                           input_formats="ND", output_formats="ND", accelerator_core="AI_CORE")
                rows.append(row)
            write_top_rows(root, rows)
            metadata = export_step_top(root)
            self.assertEqual(metadata["validation"]["included_unique_kernel_count"], 25)
            self.assertEqual(len(read_csv(root / "step_operator_top20.csv")), 80)
            all_signatures = read_csv(root / "step_operator_signature_summary.csv")
            self.assertEqual(len(all_signatures), 100)
            self.assertTrue(all(float(r["denominator_us"]) == 25 for r in all_signatures))
            self.assertTrue(all(float(r["kernel_time_share_pct"]) == 4 for r in all_signatures))

    def test_unknown_ownership_retained_in_audit_not_top(self):
        with scratch_directory() as folder:
            root = Path(folder)
            model, rows = top_fixture(root)
            model["events"][0].update(cpu_step_ids=[], association_confidence="unknown")
            for row in rows:
                if row["source_event_id"] == model["events"][0]["event_id"]:
                    row["cpu_step_ids"] = ""
            export_associations(model, root)
            write_top_rows(root, rows)
            metadata = export_step_top(root)
            self.assertEqual(metadata["validation"]["included_unique_kernel_count"], 1)
            self.assertIn("unknown_or_unverified_owner", metadata["validation"]["excluded_reasons"])


if __name__ == "__main__":
    unittest.main()
