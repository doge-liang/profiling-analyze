import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from profiling_analyze.__main__ import main


class TimelineCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profile = self.root / "profile"
        self.profile.mkdir()
        self.trace = [
            {"ph": "X", "cat": "python_function", "name": "model_runner_v1.py(1): execute_model",
             "pid": 1, "tid": 2, "ts": 100, "dur": 20, "args": {}},
            {"ph": "X", "cat": "python_function", "name": "model_runner_v1.py(1): execute_model",
             "pid": 1, "tid": 2, "ts": 200, "dur": 20, "args": {}},
        ]
        (self.profile / "trace_view.json").write_text(json.dumps(self.trace), encoding="utf-8")

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(list(args))

    def test_trace_only_and_canonical_reuse(self):
        steps = self.root / "steps"
        self.assertEqual(self.invoke("steps", "--profile", str(self.profile), "--rank-id", "rank0",
                                     "--output", str(steps)), 0)
        output = self.root / "timeline"
        self.assertEqual(self.invoke("timeline", "--profile", str(self.profile), "--associations",
                                     str(steps / "step_attribution.json"), "--output", str(output),
                                     "--step", "rank0:execute:001"), 0)
        self.assertEqual(json.loads((output / "step_attribution.json").read_text(encoding="utf-8")),
                         json.loads((steps / "step_attribution.json").read_text(encoding="utf-8")))
        self.assertTrue((output / "timeline.html").is_file())
        payload = json.loads((output / "timeline_trace.json").read_text(encoding="utf-8"))
        self.assertIn("traceEvents", payload)
        self.assertTrue(any(e.get("ph") == "X" for e in payload["traceEvents"]))

    def test_rejects_unknown_step(self):
        with self.assertRaises(SystemExit) as error:
            self.invoke("timeline", "--profile", str(self.profile), "--output", str(self.root / "bad"),
                        "--step", "local:execute:999")
        self.assertEqual(error.exception.code, 2)

    def test_input_and_populated_output_remain_protected(self):
        for output in (self.profile, self.profile / "nested", self.root):
            with self.subTest(output=output), self.assertRaises(SystemExit) as error:
                self.invoke("timeline", "--profile", str(self.profile), "--output", str(output))
            self.assertEqual(error.exception.code, 2)
        used = self.root / "used"
        used.mkdir()
        sentinel = used / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.invoke("timeline", "--profile", str(self.profile), "--output", str(used))
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
