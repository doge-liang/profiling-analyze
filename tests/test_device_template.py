import contextlib
import csv
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from profiling_analyze.device_template_data import Intervals, resource_view, rank_payload, summarize_ops, memory_summary, TIME_FIELDS
from profiling_analyze.__main__ import main
from tests.support import scratch_directory
from tests.test_device_report import fixture
from profiling_analyze.device_model import EMBED
from profiling_analyze.device_template_report import render_assets


class DeviceTemplateTests(unittest.TestCase):
    def test_resources_clip_intersections_and_never_call_unknown_activity_free(self):
        def event(a, b, category='compute', kind='AI_CORE'):
            return dict(a=a, b=b, category=category, kind=kind)
        rows = [event(0, 5), event(8, 10), event(3, 7, 'fused_communication'), event(11, 13, '')]
        view = resource_view(rows, 0, 15, Intervals((x['a'], x['b']) for x in rows), True)
        self.assertEqual(view['times']['compute'], 7)
        self.assertEqual(view['times']['comm'], 4)
        self.assertEqual(view['times']['overlap'], 2)
        self.assertEqual(view['times']['free'], 4)
        self.assertIsNone(view['times']['memory'])
        self.assertIsNone(view['synchronous_ns'])
        self.assertEqual(sum(c[1] for c in view['cells']), 15)
        self.assertEqual(view['intervals']['free'], [(7, 8), (10, 11), (13, 15)])

    def test_unverified_free_stays_missing(self):
        view = resource_view([], 0, 10, Intervals([]), False)
        self.assertIsNone(view['times']['free'])
        self.assertEqual(view['intervals']['free'], [])

    def test_operator_aggregation_preserves_missing_pmu_and_zero(self):
        rows = [dict(id='one'), dict(id='two')]
        kernels = {'one': [2, 5, [0, None], [2, None], 8], 'two': [2, 7, [.5, None], [3, None], 9]}
        result = summarize_ops(rows, kernels)[0]
        self.assertEqual(result[:5], [2, 2, 12, 5, 7])
        self.assertEqual(result[5], [[.5, 2], [0.0, 0]])
        self.assertEqual(result[6], [[5.0, 2], [0.0, 0]])

    def test_memory_pipelines_preserve_overlap_missing_zero_and_window_boundary(self):
        def kernel(duration, **values):
            return [0, duration, [], [values.get(f) for f in TIME_FIELDS], 1]
        rows = [dict(id='one', a=0, b=10), dict(id='zero', a=1, b=4),
                dict(id='missing', a=3, b=5), dict(id='crossing', a=9, b=12)]
        kernels = {
            'one': kernel(10, **{'aic_mte2_time(us)': .009, 'aiv_mte3_time(us)': .008,
                                'aic_mte1_time(us)': .005, 'aic_fixpipe_time(us)': .004}),
            'zero': kernel(3, **{'aiv_mte2_time(us)': 0}),
            'missing': kernel(2),
            'crossing': kernel(3, **{'aiv_mte2_time(us)': 100}),
        }
        summary = memory_summary(rows, kernels, 0, 10)
        self.assertIsNone(summary['total_ns'])
        self.assertNotIn('covered_kernel_duration_ns', summary)
        self.assertEqual(summary['eligible_kernels'], 3)
        self.assertEqual(summary['excluded_boundary_kernels'], 1)
        self.assertEqual(summary['fields']['aiv_mte2_time(us)']['total_us'], 0)
        self.assertEqual(summary['fields']['aiv_mte2_time(us)']['valid_kernels'], 1)
        self.assertIsNone(summary['fields']['aic_mte3_time(us)']['total_us'])
        self.assertIsNone(summary['fields']['aiv_mte2_time(us)']['ratio'])
        self.assertIsNone(memory_summary([rows[2]], kernels)['total_ns'])

    def test_new_template_is_formal_cli_and_retains_original_membership(self):
        with scratch_directory() as folder:
            root = Path(folder); manifest, reviewed, _, _ = fixture(root)
            host = root/'capture/PROF_metadata/host'; host.mkdir(parents=True)
            (host/'start_info').write_text(json.dumps(dict(collectionDateBegin='2026-01-02 03:04:05')), encoding='utf-8')
            (host/'end_info').write_text(json.dumps(dict(collectionDateEnd='2026-01-02 03:04:15')), encoding='utf-8')
            with patch('profiling_analyze.device_model.REVIEWED_CONTRACT', reviewed), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['device-report', '--manifest', str(manifest), '--output', str(root/'original')]), 0)
                with patch('profiling_analyze.report_presentation.capture_sessions', side_effect=AssertionError('Original capture must not be required')):
                    self.assertEqual(main(['device-template', '--input', str(root/'original'), '--output', str(root/'new')]), 0)
            old = json.loads((root/'original/report_data.json').read_text(encoding='utf-8'))
            data = rank_payload(root/'original', old['ranks'][0])
            self.assertEqual([p['cycle_id'] for p in data['periods']], [p['cycle_id'] for p in old['ranks'][0]['stats']['cycles']])
            self.assertEqual([p['resources']['times']['free'] for p in data['periods']], [p['free_ns'] for p in old['ranks'][0]['stats']['cycles']])
            page = (root/'new/workload_report.html').read_text(encoding='utf-8')
            script = (root/'new/assets/report.js').read_text(encoding='utf-8')
            self.assertNotIn('evidence-mode', page)
            self.assertNotIn('rank-buttons', page)
            self.assertNotIn('__MEAN_TRACE__', script)
            self.assertNotIn('__CONTRIBUTION__', script)
            self.assertNotIn('__MULTI_RANK__', script)
            self.assertNotIn('__MULTI_RANK_HELPERS__', script)
            self.assertIn('id="multi-rank-chart"', page)
            self.assertIn('id="contribution-sort"', page)
            self.assertIn('type="range"', script)
            self.assertIn('Target / Draft', page)
            self.assertNotIn('generate(r,s)', script)
            overview = json.loads((root/'new/data/overview.js').read_text(encoding='utf-8')[len('window.REPORT_DATA='):-1])
            self.assertTrue(all('resource_times' in record for record in overview['records']))
            self.assertNotIn('id="host-processing-card"', page)
            self.assertNotIn('id="host-api-table"', page)
            self.assertIn('NPU 阶段耗时', page)
            named = json.loads((root/'new/report_presentation.json').read_text(encoding='utf-8'))
            self.assertIn('260102030405', named['filename'])
            self.assertLessEqual(len(named['filename']),64)
            self.assertEqual((root/'new'/named['filename']).read_text(encoding='utf-8'), page)

    def test_analysis_scope_generates_only_requested_cards(self):
        with scratch_directory() as folder:
            root = Path(folder)
            npu = render_assets(root, analysis_scope='npu')
            self.assertNotIn('Host 处理阶段', npu)
            self.assertNotIn('Host 下发开销', npu)
            self.assertIn('NPU 阶段耗时', npu)
            both = render_assets(root, analysis_scope='host_npu')
            self.assertIn('id="host-processing-card"', both)
            self.assertIn('id="host-api-table"', both)
            self.assertIn('Host 与 NPU 阶段耗时', both)
            script = (root/'assets/report.js').read_text(encoding='utf-8')
            self.assertIn('const ANALYSIS_SCOPE="host_npu";', script)
            with self.assertRaises(ValueError): render_assets(root, analysis_scope='invalid')

    def test_embedding_indices_are_network_input_not_weight_matrix(self):
        with scratch_directory() as folder:
            root = Path(folder); manifest, reviewed, _, _ = fixture(root)
            path = root/'capture/ASCEND_PROFILER_OUTPUT/kernel_details.csv'
            with path.open(newline='') as handle:
                reader = csv.DictReader(handle); fields = reader.fieldnames; rows = list(reader)
            for row in rows:
                if row['Name'] == EMBED:
                    row['Input Data Types'] = 'BFLOAT16;INT64;INT64'
                    row['Input Formats'] = 'ND;ND;ND'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
            with patch('profiling_analyze.device_model.REVIEWED_CONTRACT', reviewed), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['device-report', '--manifest', str(manifest), '--output', str(root/'report')]), 0)
            data = json.loads((root/'report/data/rank-8.js').read_text(encoding='utf-8').split(',', 1)[1][:-2])
            self.assertEqual(len(data['inputs']), 6)
            self.assertTrue(all(x['shape'] == '8' and x['dtype'] == 'INT64' for x in data['inputs']))


if __name__ == '__main__':
    unittest.main()
