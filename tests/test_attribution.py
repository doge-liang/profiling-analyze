import csv
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from profiling_analyze.attribution import build_associations, export_associations, load_associations
from profiling_analyze.__main__ import main
from profiling_analyze.stages import export_data_copies
from tests.support import scratch_directory
from tests import test_cli


def execute(start=0, duration=10, pid=1):
    return dict(ph="X", name="model_runner_v1.py(1): execute_model", pid=pid, tid=1, ts=start, dur=duration)


def device(start, duration=3, task=1, stream=5, graph=None):
    args = {"Physic Stream Id": stream, "Task Id": task, "Task Type": "AI_CORE"}
    if graph is not None:
        args.update({"Model Id": 8, "connection_id": graph})
    return dict(ph="X", name="HcPre" if task == 1 else "kernel", pid=9, tid=stream, ts=start, dur=duration, args=args)


def flow(start, finish, ident=1, stream=5, **extra):
    return [dict(ph="s", cat="async_npu", name="torch_to_npu", pid=1, tid=1, ts=start, id=ident, **extra),
            dict(ph="f", cat="async_npu", name="torch_to_npu", pid=9, tid=stream, ts=finish, id=ident, **extra)]


class AttributionTests(unittest.TestCase):
    def test_async_overlap_does_not_reassign_or_clip(self):
        events = [execute(), execute(11, 20), device(15, 30)] + flow(2, 15)
        model = build_associations(events, "rank0")
        row = model["events"][0]
        self.assertEqual(row["cpu_step_ids"], ["rank0:execute:000"])
        self.assertEqual(row["end_ns"], 45000)
        self.assertEqual(row["intersecting_cpu_candidates"], ["rank0:execute:001"])
        self.assertEqual(model["steps"][0]["associated_device_end_ns"], 45000)
        self.assertIsNone(model["steps"][0]["execute_to_device_end_ns"])
        self.assertEqual(model["steps"][0]["phase"], "unknown")
        self.assertTrue(any(i["kind"] == "cross_boundary" for i in model["issues"]))

    def test_missing_links_and_truncated_flow_are_unknown(self):
        events = [execute(), device(2)] + flow(1, 2)[:1]
        model = build_associations(events)
        self.assertEqual(model["events"][0]["association_confidence"], "unknown")
        self.assertEqual(model["metadata"]["excluded_complete_step_count"], 1)
        self.assertTrue(model["issues"])

    def test_reused_flow_id_never_pairs_by_time_or_last_write(self):
        events = [execute(), execute(20), device(5), device(25)] + flow(1, 5) + flow(21, 25)
        model = build_associations(events)
        self.assertFalse(model["flow_links"])
        self.assertTrue(all(not row["cpu_step_ids"] for row in model["events"]))
        self.assertEqual(model["issues"][0]["kind"], "conflict")

    def test_scoped_flow_ids_do_not_collide(self):
        events = [execute(), device(5), device(8)] + flow(1, 5, scope="a") + flow(2, 8, scope="b")
        model = build_associations(events)
        self.assertEqual(len(model["flow_links"]), 2)
        self.assertTrue(all(row["association_confidence"] == "evidence_linked" for row in model["events"]))
        local = flow(1, 5)
        for event in local:
            event.pop("id")
            event["id2"] = {"local": 1}
        model = build_associations([execute(), device(5)] + local)
        self.assertFalse(model["flow_links"], "process-local IDs cannot bridge pids")

    def test_graph_membership_not_cpu_window_and_no_unverified_propagation(self):
        events = [execute(), device(5, task=1, graph=7), device(40, task=2, graph=7)] + flow(1, 5)
        model = build_associations(events)
        self.assertEqual(model["forwards"][0]["member_indices"], [1, 2])
        self.assertEqual(model["forwards"][0]["device_end_ns"], 43000)
        self.assertEqual(model["events"][1]["cpu_step_ids"], [])
        self.assertFalse(model["forwards"][0]["role_verified"])

    def test_multistream_replay_segmentation_and_truncation(self):
        events = [device(10, task=1, graph=7), device(11, task=2, graph=7),
                  device(20, task=1, graph=7), device(21, task=2, graph=7),
                  device(30, task=5, stream=6, graph=7), device(40, task=5, stream=6, graph=7)]
        model = build_associations(events)
        self.assertEqual(len(model["forwards"]), 2)
        self.assertEqual(model["forwards"][0]["member_indices"], [0, 1, 4])
        self.assertEqual(model["forwards"][0]["association_confidence"], "graph_sequence_inferred")
        truncated = build_associations(events[:-1])
        self.assertEqual(truncated["forwards"][0]["association_confidence"], "conflict")
        self.assertTrue(any("truncation" in i["reason"] for i in truncated["issues"]))

    def test_shared_graph_and_conflicting_direct_owners(self):
        events = [execute(), execute(20), device(5, graph=7), device(25, task=2, graph=7)] + flow(1, 5) + flow(21, 25, 2)
        model = build_associations(events)
        self.assertTrue(any(i["kind"] == "shared" for i in model["issues"]))
        events += flow(22, 5, 3)
        model = build_associations(events)
        self.assertEqual(model["events"][0]["association_confidence"], "conflict")
        self.assertEqual(model["steps"][0]["associated_device_count"], 0)

    def test_draft_role_is_candidate_even_when_device_runs_after_next_execute(self):
        call = dict(ph="X", name="/deepseek_v4/dspark.py(1): forward", pid=1, tid=1, ts=1, dur=3)
        model = build_associations([execute(), execute(12), call, device(30)] + flow(2, 30))
        forward = model["forwards"][0]
        self.assertEqual(forward["role"], "draft_mtp_candidate")
        self.assertFalse(forward["role_verified"])
        self.assertEqual(forward["device_start_ns"], 30000)

    def test_artifact_binding_and_output_safety(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(folder)
            profile, config = test_cli.PipelineTests().make_profile(root)
            self.assertEqual(main(["steps", "--profile", str(profile), "--output", str(root / "steps")]), 0)
            artifact = root / "steps" / "step_attribution.json"
            events = json.loads((profile / "trace_view.json").read_text())["traceEvents"]
            self.assertEqual(load_associations(artifact, events)["schema_version"], 1)
            events[0]["dur"] = 99
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_associations(artifact, events)
            with self.assertRaises(SystemExit):
                main(["steps", "--profile", str(profile), "--output", str(profile)])
            for command in ("stages", "communication", "copies"):
                argv = [command, "--profile", str(profile), "--output", str(root / command), "--associations", str(artifact)]
                if command == "stages":
                    argv += ["--config", str(config)]
                self.assertEqual(main(argv), 0)
                self.assertEqual(json.loads((root / command / "step_attribution.json").read_text()), load_associations(artifact))
            self.assertEqual(main(["top", "--input", str(root / "stages"), "--output", str(root / "top")]), 0)
            self.assertEqual((root / "top" / "step_attribution.json").read_bytes(), artifact.read_bytes())

    def test_missing_fifo_cli_still_emits_causal_artifacts(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            profile = root / "input"
            profile.mkdir()
            (profile / "trace_view.json").write_text(json.dumps([execute(), device(30)] + flow(1, 30)))
            self.assertEqual(main(["communication", "--profile", str(profile), "--output", str(root / "out")]), 0)
            metadata = json.loads((root / "out" / "communication_metadata.json").read_text())
            self.assertEqual(metadata["legacy_fifo_status"], "unavailable")
            self.assertTrue((root / "out" / "event_associations.csv").is_file())

    def test_copy_unified_mode_blanks_cross_clock_legacy_mode_preserved(self):
        phase = dict(ph="X", cat="python_function", name="model_runner_v1.py(2): _prepare_inputs", pid=1, tid=1, ts=0, dur=8)
        host = dict(ph="X", cat="cpu_op", name="acl_memcpy_host_to_device", pid=1, tid=1, ts=1, dur=3)
        events = [execute(), phase, host, device(30)] + flow(2, 30)
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            legacy = export_data_copies(events, root / "legacy", 0)
            unified = export_data_copies(events, root / "unified", 0, associations=build_associations(events))
            self.assertEqual(legacy[0]["host_to_device_complete_us"], 32)
            self.assertEqual(unified[0]["host_to_device_complete_us"], "")
            self.assertEqual(unified[0]["execution_id"], "local:execute:000")
            self.assertEqual(unified[0]["device_duration_sum_us"], 3)
