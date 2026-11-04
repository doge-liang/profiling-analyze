import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from profiling_analyze.attribution import build_associations, export_associations
from profiling_analyze.stages import analyze as analyze_stages, export_top20_scope
from profiling_analyze.step_statistics import canonical_semantics, export_step_communication, export_step_top
from profiling_analyze.timeline import analyze as analyze_timeline, RUNTIME_PHASE_WARNING
from tests import test_cli
from tests.support import scratch_directory
from tests.test_step_statistics import device, execute, flow, read_csv, top_fixture, write_top_rows
from tests.test_timeline import fixture as timeline_fixture, read_payload


ROLE_SCOPE = "source_model_role_not_membership_completeness"
PHASE_EVIDENCE = "runtime_source_config_and_observed_replay_branch"


def confirm(model, step_ids, forward_ids):
    model["runtime_evidence"] = dict(source_authority="user_confirmed_runtime_tree",
                                     adapter="synthetic_reviewed_source", sources={})
    for step in model["steps"]:
        if step["cpu_step_id"] in step_ids:
            step.update(phase="decode_path", phase_evidence=PHASE_EVIDENCE,
                        execution_contract="source_confirmed_trace_matched", request_phase="unknown")
    for forward in model["forwards"]:
        if forward["device_forward_id"] in forward_ids:
            forward.update(phase="decode_path", role_verified=True,
                           role_verification_scope=ROLE_SCOPE, role_evidence="reviewed_source_model_role")


def mixed_top_fixture(directory):
    first = device("HcPre", 25, 20, graph=7)
    second = device("HcPre", 125, 20, graph=8)
    events = [execute(), execute(100), first, second]
    events += flow(1, first, 1) + flow(101, second, 2)
    model = build_associations(events, "rank0")
    rows = []
    for index, source in enumerate(model["events"]):
        rows.append(dict(forward_id=f"main_{index:03d}", stage_id=f"stage{index}", model="main",
                         layer_id="0", layer_type="HCA", stage="attention", association="forward_member",
                         kernel_id=str(index), name=source["name"], stream_id=str(source["stream"]),
                         duration_us="20", start_us=str(source["start_ns"] / 1000),
                         end_us=str(source["end_ns"] / 1000), input_shapes="1,4", input_dtypes="FP16",
                         output_shapes="1,4", output_dtypes="FP16", input_formats="ND", output_formats="ND",
                         accelerator_core="AI_CORE", compute_step="", step_evidence="", aic_mac_ratio="0.5",
                         cpu_step_ids=";".join(source["cpu_step_ids"]), source_event_id=source["event_id"],
                         device_forward_id=source["device_forward_ids"][0], causal_association="inferred",
                         execution_phase="bogus_csv_phase", role_verified=True, role_evidence="bogus_csv_role"))
    write_top_rows(directory, rows)
    export_associations(model, directory)
    return events, model


class RuntimeLabelTests(unittest.TestCase):
    def test_exact_canonical_ids_mixed_and_legacy_defaults(self):
        steps = {"s1": dict(phase="decode_path"), "s2": dict(phase="unknown")}
        forwards = {"f1": dict(role="main_candidate", role_verified=True, role_evidence="source"),
                    "f2": dict(role="main_candidate", role_verified=False)}
        mixed = canonical_semantics(steps, forwards, ["s1", "s2"], ["f1", "f2"])
        self.assertEqual(mixed["phase"], "mixed")
        self.assertFalse(mixed["role_verified"])
        self.assertIn("source", mixed["role_evidence"])
        self.assertEqual(canonical_semantics(steps, forwards, ["s1"], ["f1"])["phase"], "decode_path")
        self.assertFalse(canonical_semantics(steps, forwards, ["s1"], ["f1", "f10"])["role_verified"])
        self.assertEqual(canonical_semantics(steps, forwards, ["s10"], ["f1"])["phase"], "unknown")
        self.assertEqual(canonical_semantics({}, {})["phase"], "unknown")
        self.assertFalse(canonical_semantics({}, {})["role_verified"])
        forwards["f1"]["role_verified"] = "False"
        self.assertFalse(canonical_semantics(steps, forwards, ["s1"], ["f1"])["role_verified"])

    def test_operator_legacy_defaults_do_not_trust_csv_labels(self):
        with scratch_directory() as folder:
            directory = Path(folder)
            model, rows = top_fixture(directory)
            for row in rows:
                row.update(execution_phase="decode_path", role_verified=True, role_evidence="untrusted_csv")
            write_top_rows(directory, rows)
            metadata = export_step_top(directory)
            self.assertEqual(metadata["status"], "available")
            self.assertEqual(metadata["phase"], "unknown")
            self.assertFalse(metadata["role_verified"])
            self.assertFalse(metadata["runtime_source_confirmation"]["runtime_evidence_present"])
            for row in read_csv(directory / "step_operator_signature_summary.csv"):
                self.assertEqual(row["execution_phase"], "unknown")
                self.assertEqual(row["role_verified"], "False")
                self.assertNotIn("untrusted_csv", row["role_evidence"])
            export_top20_scope(directory, "legacy.csv", [("main", "all", "all")])
            self.assertTrue(all(row["execution_phase"] == "unknown" for row in read_csv(directory / "legacy.csv")))

    def test_operator_mixed_signatures_and_metadata_preserve_metrics(self):
        with scratch_directory() as folder:
            directory = Path(folder)
            events, model = mixed_top_fixture(directory)
            self.assertEqual(len(model["forwards"]), 2)
            export_step_top(directory)
            baseline = read_csv(directory / "step_operator_signature_summary.csv")
            sid, fid = model["steps"][0]["cpu_step_id"], model["forwards"][0]["device_forward_id"]
            confirm(model, [sid], [fid])
            export_associations(model, directory)
            before = deepcopy(model)
            metadata = export_step_top(directory)
            self.assertEqual(model, before)
            self.assertEqual(metadata["phase"], "per_step")
            self.assertFalse(metadata["role_verified"])
            self.assertEqual(metadata["runtime_source_confirmation"]["source_confirmed_step_count"], 1)
            self.assertEqual(metadata["runtime_source_confirmation"]["source_authority"], "user_confirmed_runtime_tree")
            self.assertEqual(metadata["runtime_source_confirmation"]["verified_forward_count"], 1)
            self.assertEqual(metadata["runtime_evidence"], model["runtime_evidence"])
            signatures = read_csv(directory / "step_operator_signature_summary.csv")
            measured_fields = ("cpu_step_id", "model_scope", "count", "total_duration_us", "denominator_us",
                               "kernel_time_share_pct", "source_event_ids", "device_forward_ids", "association_confidences")
            self.assertEqual([[row[field] for field in measured_fields] for row in signatures],
                             [[row[field] for field in measured_fields] for row in baseline])
            confirmed = next(row for row in signatures if row["cpu_step_id"] == sid and row["model_scope"] == "main")
            self.assertEqual(confirmed["execution_phase"], "decode_path")
            self.assertEqual(confirmed["phase_evidence"], PHASE_EVIDENCE)
            self.assertEqual(confirmed["request_phase"], "unknown")
            self.assertEqual(confirmed["role_verified"], "True")
            self.assertEqual(confirmed["role_verification_scope"], ROLE_SCOPE)
            combined = next(row for row in signatures if row["cpu_step_id"] == "ALL_UNIQUE_STEPS" and row["model_scope"] == "all")
            self.assertEqual(combined["execution_phase"], "mixed")
            self.assertEqual(combined["role_verified"], "False")
            self.assertIn("reviewed_source_model_role", combined["role_evidence"])
            self.assertNotIn("bogus_csv", json.dumps(signatures))
            details = read_csv(directory / "step_operator_details.csv")
            self.assertEqual(next(row for row in details if row["cpu_step_id"] == sid)["execution_phase"], "decode_path")
            report = (directory / "step_operator_report.html").read_text(encoding="utf-8")
            self.assertIn(RUNTIME_PHASE_WARNING, report)
            self.assertNotIn("phase 与完整性未验证", report)
            export_top20_scope(directory, "legacy.csv", [("main", "all", "all")])
            legacy = read_csv(directory / "legacy.csv")
            self.assertEqual(legacy[0]["execution_phase"], "mixed")
            self.assertEqual(legacy[0]["role_verified"], "False")
            comm_meta = export_step_communication(directory, events, model)
            self.assertEqual(comm_meta["phase"], "per_step")
            summaries = read_csv(directory / "step_communication_summary.csv")
            self.assertEqual(next(row for row in summaries if row["cpu_step_id"] == sid and row["clock_domain"] == "device")["phase"], "decode_path")

    def test_timeline_confirmed_labels_keep_membership_clock_and_ascii_qualifiers(self):
        events, model = timeline_fixture()
        with scratch_directory() as folder:
            directory = Path(folder)
            analyze_timeline(events, model, directory)
            baseline = read_payload(directory)
            sid = model["steps"][0]["cpu_step_id"]
            verified = [row["device_forward_id"] for row in model["forwards"] if row["role"] != "graph_unknown"]
            confirm(model, [sid], verified)
            model["forwards"][2].update(semantic_role="graph_synchronization_management",
                                         role_evidence="observed_reset_notify_members_only; not_model_forward")
            before = deepcopy(model)
            metadata = analyze_timeline(events, model, directory)
            self.assertEqual(model, before)
            payload = read_payload(directory)
            for old, new in zip(baseline["records"], payload["records"]):
                for field in ("id", "start", "end", "duration_ns", "steps", "forward_ids", "quality", "included"):
                    self.assertEqual(old[field], new[field], field)
            forward = next(row for row in payload["records"] if row["id"] == verified[1])
            self.assertEqual(forward["phase"], "decode_path")
            self.assertTrue(forward["role_verified"])
            self.assertEqual(forward["role_verification_scope"], ROLE_SCOPE)
            self.assertIn("源码角色确认", forward["name"])
            self.assertIn("推定/部分观测", forward["label"])
            self.assertNotIn("MTP 未验证", forward["name"])
            auxiliary = next(row for row in payload["records"] if row["id"] == model["forwards"][2]["device_forward_id"])
            self.assertEqual(auxiliary["role"], "graph_unknown")
            self.assertEqual(auxiliary["semantic_role"], "graph_synchronization_management")
            self.assertIn("非模型 FORWARD", auxiliary["name"])
            self.assertFalse(auxiliary["role_verified"])
            self.assertFalse(payload["steps"][0]["role_verified"], "unknown auxiliary role must not become verified")
            self.assertEqual(metadata["clocks"], "unverified")
            self.assertEqual(metadata["runtime_source_confirmation"]["verified_forward_count"], 2)
            self.assertIn(RUNTIME_PHASE_WARNING, (directory / "timeline.html").read_text(encoding="utf-8"))
            stage = next(row for row in read_csv(directory / "timeline_stages.csv") if row["stage_id"] == verified[1])
            self.assertEqual(stage["role_verified"], "True")
            self.assertEqual(stage["phase_evidence"], PHASE_EVIDENCE)
            self.assertEqual(stage["completeness"], "partial_observation")
            parsed = json.loads((directory / "timeline_trace.json").read_bytes())

            def assert_ascii(value):
                if isinstance(value, str):
                    self.assertTrue(value.isascii(), value)
                elif isinstance(value, dict):
                    for key, item in value.items():
                        assert_ascii(key)
                        assert_ascii(item)
                elif isinstance(value, list):
                    for item in value:
                        assert_ascii(item)

            assert_ascii(parsed)
            trace_forward = next(row for row in parsed["traceEvents"] if row.get("args", {}).get("stage_id") == verified[1])
            self.assertIn("source model role confirmed", trace_forward["name"])
            self.assertIn("device membership remains inferred/partial", trace_forward["name"])
            self.assertNotIn("MTP semantics unverified", trace_forward["name"])
            self.assertEqual(trace_forward["args"]["role_evidence"], "reviewed_source_model_role")

    def test_timeline_old_artifact_defaults_and_mixed_step_filter(self):
        events, model = timeline_fixture()
        for row in model["steps"] + model["forwards"]:
            row.pop("phase", None)
            row.pop("role_verified", None)
        with scratch_directory() as folder:
            directory = Path(folder)
            analyze_timeline(events, model, directory)
            payload = read_payload(directory)
            self.assertTrue(all(row["phase"] == "unknown" for row in payload["records"]))
            self.assertTrue(all(not row["role_verified"] for row in payload["records"]))
            self.assertTrue(any("MTP 未验证" in row["name"] for row in payload["records"]))
            events, model = mixed_top_fixture(directory)
            confirm(model, [model["steps"][0]["cpu_step_id"]], [model["forwards"][0]["device_forward_id"]])
            analyze_timeline(events, model, directory)
            self.assertEqual({row["phase"] for row in read_payload(directory)["steps"]}, {"unknown", "decode_path"})
            analyze_timeline(events, model, directory, step_ids=[model["steps"][1]["cpu_step_id"]])
            self.assertEqual({row["phase"] for row in read_payload(directory)["steps"]}, {"unknown"})
            self.assertNotIn(RUNTIME_PHASE_WARNING, (directory / "timeline.html").read_text(encoding="utf-8"))

    def test_stages_and_signature_exports_follow_canonical_ids(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            directory = Path(folder)
            profile, config = test_cli.PipelineTests().make_profile(directory)
            events = json.loads((profile / "trace_view.json").read_text(encoding="utf-8"))["traceEvents"]
            events += flow(-1.5, events[0], 1)
            model = build_associations(events, "rank0")
            sid, fid = model["steps"][0]["cpu_step_id"], model["forwards"][0]["device_forward_id"]
            self.assertEqual(model["forwards"][0]["cpu_step_ids"], [sid])
            output = directory / "stages"
            output.mkdir()
            args = SimpleNamespace(profile=profile, config=config, output=output, main_stream=None)
            analyze_stages(args, associations=model, events=events)
            files = ("forwards.csv", "stages.csv", "stage_operators.csv", "stage_operator_summary.csv")
            baseline = {name: read_csv(output / name) for name in files}
            confirm(model, [sid], [fid])
            before = deepcopy(model)
            analyze_stages(args, associations=model, events=events)
            self.assertEqual(model, before)
            for filename in files:
                for old, row in zip(baseline[filename], read_csv(output / filename)):
                    self.assertEqual(row["execution_phase"], "decode_path")
                    self.assertEqual(row["role_verified"], "True")
                    self.assertEqual(row["phase_evidence"], PHASE_EVIDENCE)
                    self.assertEqual(row["role_verification_scope"], ROLE_SCOPE)
                    self.assertEqual(row["role_evidence"], "reviewed_source_model_role")
                    for field in old:
                        if field.endswith(("_us", "_ns", "_count")) or field in ("device_forward_id", "cpu_step_ids", "source_event_id", "causal_association"):
                            self.assertEqual(old[field], row[field], (filename, field))
            metadata = json.loads((output / "analysis_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["execution_phase"], "decode_path")
            self.assertEqual(metadata["runtime_source_confirmation"]["source_confirmed_step_count"], 1)
            self.assertEqual(metadata["runtime_evidence"], model["runtime_evidence"])
