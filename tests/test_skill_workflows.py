"""Observable CLI workflows used to evaluate the profiling-analyze skill.

This tests artifacts, not the wording of the skill or an invented trigger regex.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tests.support import scratch_directory
from tests import test_cli
from tests.test_attribution import execute, device, flow


class SkillWorkflowTests(unittest.TestCase):
    def invoke(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "profiling_analyze", *map(str, args)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        if code:
            self.assertIn("error:", result.stderr)
        return result

    @staticmethod
    def hashes(root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def test_seven_commands_reproduce_identical_artifacts(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile, config = test_cli.PipelineTests().make_profile(root)
            original = self.hashes(profile)
            original_config = config.read_bytes()
            runs = []
            for run in (root / "first", root / "second"):
                artifact = run / "steps" / "step_attribution.json"
                self.invoke("steps", "--profile", profile, "--rank-id", "eval", "--output", run / "steps")
                for command in ("timeline", "stages", "copies", "communication", "report"):
                    args = [command, "--profile", profile, "--associations", artifact,
                            "--output", run / command]
                    if command == "stages":
                        args += ["--config", config]
                    self.invoke(*args)
                    copied = run / command / "step_attribution.json"
                    if command == "report":
                        copied = run / command / "associations" / "step_attribution.json"
                    self.assertEqual(copied.read_bytes(), artifact.read_bytes())
                self.invoke("top", "--input", run / "stages", "--output", run / "top")
                self.assertEqual((run / "top" / "step_attribution.json").read_bytes(), artifact.read_bytes())
                runs.append(run)
            self.assertEqual(self.hashes(profile), original)
            self.assertEqual(config.read_bytes(), original_config)
            # No normalisation: includes JSON, CSV, metadata, and offline HTML bytes.
            self.assertEqual(self.hashes(runs[0]), self.hashes(runs[1]))

    def test_trace_only_keeps_measurable_results_and_reports_missing_inputs(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile = root / "input"
            profile.mkdir()
            events = [execute(), device(30)] + flow(1, 30)
            (profile / "trace_view.json").write_text(json.dumps(events), encoding="utf-8")
            before = self.hashes(profile)
            self.invoke("steps", "--profile", profile, "--output", root / "steps")
            artifact = root / "steps" / "step_attribution.json"
            self.invoke("communication", "--profile", profile, "--associations", artifact,
                        "--output", root / "communication")
            metadata = json.loads((root / "communication" / "communication_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["legacy_fifo_status"], "unavailable")
            model = json.loads(artifact.read_text(encoding="utf-8"))
            self.assertEqual(model["steps"][0]["associated_device_end_ns"], 33000)
            self.assertIsNone(model["steps"][0]["execute_to_device_end_ns"])
            failure = self.invoke("report", "--profile", profile, "--output", root / "report", code=2)
            self.assertIn("kernel_details.csv", failure.stderr)
            self.assertFalse((root / "report" / "workload_report.html").exists())
            self.assertEqual(self.hashes(profile), before)

    def test_conflicting_flows_remain_unassigned_in_cli_artifact(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile = root / "input"
            profile.mkdir()
            events = [execute(), execute(20), device(5), device(25)] + flow(1, 5) + flow(21, 25)
            (profile / "trace_view.json").write_text(json.dumps(events), encoding="utf-8")
            self.invoke("steps", "--profile", profile, "--output", root / "steps")
            model = json.loads((root / "steps" / "step_attribution.json").read_text(encoding="utf-8"))
            self.assertFalse(model["flow_links"])
            self.assertTrue(any(row["kind"] == "conflict" for row in model["issues"]))
            self.assertTrue(all(not row["cpu_step_ids"] for row in model["events"]))
            self.assertTrue(all(row["associated_device_count"] == 0 for row in model["steps"]))

    def test_malformed_trace_and_stale_artifact_stop_downstream(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile, _ = test_cli.PipelineTests().make_profile(root)
            self.invoke("steps", "--profile", profile, "--output", root / "steps")
            trace = profile / "trace_view.json"
            events = json.loads(trace.read_text(encoding="utf-8"))
            events["traceEvents"][0]["dur"] = 99
            trace.write_text(json.dumps(events), encoding="utf-8")
            self.invoke("timeline", "--profile", profile, "--associations",
                        root / "steps" / "step_attribution.json", "--output", root / "stale", code=2)
            self.assertFalse((root / "stale" / "timeline.html").exists())
            trace.write_text('{"unsupported": []}', encoding="utf-8")
            before = self.hashes(profile)
            self.invoke("steps", "--profile", profile, "--output", root / "invalid", code=2)
            self.assertFalse((root / "invalid" / "step_attribution.json").exists())
            self.assertEqual(self.hashes(profile), before)


if __name__ == "__main__":
    unittest.main()
