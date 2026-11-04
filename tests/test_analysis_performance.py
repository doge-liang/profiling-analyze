"""Equivalence and work-count checks for invocation-local reuse and parallelism."""
import copy
import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from profiling_analyze.analysis_context import AnalysisContext
from profiling_analyze import workload_data as wd
from profiling_analyze.rank_timing import build_timing_report
from profiling_analyze.rank_resources import build_resource_report
from profiling_analyze.__main__ import main
from tests.support import scratch_directory
from tests import test_cli
from tests.test_workload_data import fixture, digest, estimate, HARDWARE, FIELDS


class PreparationTests(unittest.TestCase):
    def test_shared_preparation_preserves_full_results_and_does_expensive_work_once(self):
        events, model, kernels, add = fixture((0, 100, 200))
        add('gemm', 1, 4)
        add('gemm', 102, 6, step=1)
        add('draft', 112, 3, step=1, scope='draft')
        add('gemm', 201, 8, step=2)
        digest(events, model)
        before = copy.deepcopy((events, model))
        with scratch_directory() as folder:
            path = Path(folder)/'kernels.csv'
            with path.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(reversed(kernels))  # Preserve CSV order even with indexed joins.
            expected = wd.build_report(events, model, path, hardware=HARDWARE, estimator=estimate)
            from profiling_analyze.step_statistics import validate_model
            from profiling_analyze.report_structure import build_drilldown
            with patch('profiling_analyze.analysis_context.validate_model', wraps=validate_model) as validate, \
                 patch('profiling_analyze.workload_data._match_kernels', wraps=wd._match_kernels) as match, \
                 patch('profiling_analyze.report_structure.build_drilldown', wraps=build_drilldown) as drilldown, \
                 patch('profiling_analyze.rank_resources.ResourceEstimator', return_value=estimate):
                context = AnalysisContext(events, model)
                timing = build_timing_report(events, model, _context=context, include_drilldown=False)
                self.assertIsNone(timing['drilldown'])
                build_resource_report(events, model, path, HARDWARE, _context=context)
                actual = wd.build_report(events, model, path, hardware=HARDWARE, estimator=estimate, _context=context)
                self.assertEqual(timing, build_timing_report(events, model, _context=context, include_drilldown=False))
                self.assertEqual(validate.call_count, 1)
                self.assertEqual(match.call_count, 1)
                self.assertEqual(drilldown.call_count, 1)
            self.assertEqual(actual, expected)
            self.assertEqual((events, model), before)
            with self.assertRaisesRegex(ValueError, 'different inputs'):
                build_timing_report(events, copy.deepcopy(model), _context=context)
            changed = copy.deepcopy(model)
            changed['events'][0]['end_ns'] += 1
            with self.assertRaises(ValueError):
                build_timing_report(events, changed)  # Public entry still validates.

    def test_indexed_views_equal_full_scan_views(self):
        events, model, kernels, add = fixture((0, 100, 200))
        for i in range(3):
            add('gemm', i*100+1, 4, step=i)
            add('draft', i*100+10, 3, step=i, scope='draft')
        digest(events, model)
        with scratch_directory() as folder:
            path = Path(folder)/'kernels.csv'
            with path.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader(); writer.writerows(reversed(kernels))
            actual = wd.build_report(events, model, path, hardware=HARDWARE, estimator=estimate)
            context = AnalysisContext(events, model)
            catalog = wd._EvidenceCatalog()
            matched = context.kernels(path, HARDWARE, catalog, estimate)
            views = [wd._view(selection, scope, ids, context.timing_rows(), context.rows,
                             matched, HARDWARE, context.config, catalog)
                     for selection, ids in [('overview', context.ordered[1:])] + [(sid, [sid]) for sid in context.ordered]
                     for scope in ('model', 'main', 'draft')]
            # build_report adds gap metrics after constructing the views.
            reference = copy.deepcopy(actual)
            reference['views'] = wd._jsonable(views)
            wd.refresh_gap_metrics(reference)
            self.assertEqual(actual['views'], reference['views'])


class ParallelAndExportTests(unittest.TestCase):
    def make_manifest(self, root):
        ranks = []
        for rank in ('0', '1'):
            folder = root/rank
            folder.mkdir()
            profile, _ = test_cli.PipelineTests().make_profile(folder)
            trace = json.loads((profile/'trace_view.json').read_text())
            trace['traceEvents'][0]['pid'] += int(rank)
            (profile/'trace_view.json').write_text(json.dumps(trace))
            ranks.append(dict(rank_id=rank, profile=str(profile)))
        path = root/'manifest.json'
        path.write_text(json.dumps(dict(schema_version=1, run_id='parallel-test', ranks=ranks)))
        return path, ranks

    def test_serial_and_spawned_reports_are_identical_and_exports_are_optional(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            manifest, ranks = self.make_manifest(root)
            for workers in (1, 2):
                self.assertEqual(main(['multi-rank', '--manifest', str(manifest), '--output', str(root/('out'+str(workers))),
                                       '--workers', str(workers)]), 0)
            for name in ('step_alignment.json', 'step_selection.json', 'rank_overview.json', 'rank_resources.json',
                         'rank_operators.json', 'reference/report_data.json', 'reference/timeline/timeline_trace.json',
                         'ranks/0/timing_data.json', 'ranks/1/resource_data.json'):
                self.assertEqual((root/'out1'/name).read_bytes(), (root/'out2'/name).read_bytes(), name)
            out = root/'lean'
            self.assertEqual(main(['multi-rank', '--manifest', str(manifest), '--output', str(out), '--workers', '2',
                                   '--no-timeline', '--no-association-details', '--no-detail-csv']), 0)
            full = json.loads((root/'out1/reference/report_data.json').read_text(encoding='utf-8'))
            lean = json.loads((out/'reference/report_data.json').read_text(encoding='utf-8'))
            for key in ('views', 'kernels', 'drilldown', 'audit'):
                self.assertEqual(full[key], lean[key])
            for name in ('timeline', 'associations', 'report_kernels.csv', 'report_operators.csv'):
                self.assertFalse((out/'reference'/name).exists())
            for target in lean['assets'].values():
                self.assertTrue((out/'reference'/target).is_file(), target)
            self.assertTrue((out/'ranks/0/step_attribution.json').is_file())

    def test_worker_failure_is_reported_without_final_report(self):
        from profiling_analyze.multi_rank import analyze
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            manifest, ranks = self.make_manifest(root)
            (Path(ranks[1]['profile'])/'kernel_details.csv').write_text('wrong\n1\n')
            out = root/'failed'
            with self.assertRaisesRegex(ValueError, 'missing_columns'):
                analyze(manifest, out, workers=2)
            self.assertFalse(json.loads((out/'validation.json').read_text())['passed'])
            self.assertFalse((out/'workload_report.html').exists())

    def test_invalid_workers_fail_before_output(self):
        from profiling_analyze.multi_rank import analyze
        with scratch_directory() as folder:
            root = Path(folder)
            manifest, _ = self.make_manifest(root)
            for workers in (0, -1, True, 1.5):
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    analyze(manifest, root/'invalid', workers=workers)
                self.assertFalse((root/'invalid').exists())
