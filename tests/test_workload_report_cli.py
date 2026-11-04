import csv
import hashlib
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from profiling_analyze.__main__ import main
from profiling_analyze.resource_estimates import load_hardware
from tests.support import scratch_directory
from tests import test_cli


class WorkloadReportCLITests(unittest.TestCase):
    def test_refresh_ratios_updates_saved_exports_without_trace(self):
        from profiling_analyze.workload_report import refresh_ratios
        from tests.test_workload_data import fixture, WorkloadDataTests
        with scratch_directory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            out = Path(folder)
            events, model, kernels, add = fixture()
            add('MAT', 100, 10, step=1)
            data = WorkloadDataTests().build(events, model, kernels)
            data_path = out / 'report_data.json'
            for kernel in data['kernels']:
                kernel['raw']['aic_mac_ratio'] = '0.25'
            data_path.write_text(json.dumps(data), encoding='utf-8')
            self.assertTrue(refresh_ratios(out)['passed'])
            actual = json.loads(data_path.read_text(encoding='utf-8'))
            ops = [op for view in actual['views'] for op in view['operators']]
            self.assertTrue(ops)
            self.assertTrue(all(op['resource_ratios']['cube']['value'] == 25 for op in ops))
            self.assertIn('resource_ratios', (out / 'report_operators.csv').read_text(encoding='utf-8'))
            self.assertIn('resource_ratios', (out / 'report_signatures.csv').read_text(encoding='utf-8'))
            self.assertTrue((out / 'workload_report.html').is_file())
            self.assertFalse(list(out.glob('*.new')))
            self.assertFalse(list(out.glob('*.ratio-new.html')))

    def test_batch_assumption_is_explicit_and_does_not_rewrite_measured_metrics(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(folder)
            profile, _ = test_cli.PipelineTests().make_profile(root)
            reports = []
            for name, extra in [('observed', []), ('assumed', ['--batch-size', '4'])]:
                out = root / name
                self.assertEqual(main(['report', '--profile', str(profile), '--output', str(out), *extra]), 0)
                reports.append(json.loads((out / 'report_data.json').read_text(encoding='utf-8')))
            self.assertNotIn('batch_size', reports[0]['metadata'])
            self.assertEqual(reports[1]['metadata']['batch_size']['value'], 4)
            self.assertEqual(reports[1]['metadata']['batch_size']['status'], 'assumed')
            self.assertEqual(reports[0]['views'], reports[1]['views'])
            self.assertIn('--batch-size 4', (root / 'assumed' / 'run_parameters.md').read_text(encoding='utf-8'))
            for invalid in ('0', '-1', '1.5'):
                with self.assertRaises(SystemExit) as error:
                    main(['report', '--profile', str(profile), '--output', str(root / 'invalid'), '--batch-size', invalid])
                self.assertEqual(error.exception.code, 2)
                self.assertFalse((root / 'invalid').exists())

    def test_complete_offline_report_and_companions_without_stage_dependency(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);profile,_=test_cli.PipelineTests().make_profile(root)
            source=(profile/'trace_view.json').read_bytes()
            before=hashlib.sha256(source).hexdigest()
            out=root/'report'
            self.assertEqual(main(['report','--profile',str(profile),'--rank-id','r','--output',str(out)]),0)
            data=json.loads((out/'report_data.json').read_text(encoding='utf-8'))
            self.assertEqual(data['metadata']['first_step_id'],'r:execute:000')
            self.assertEqual(data['metadata']['overview_step_ids'],[])
            self.assertEqual(data['hardware']['source'],'default_assumption_not_measured_hardware')
            self.assertEqual(len(data['views']),6)
            for v in data['views']:
                if v['selection']=='overview':
                    self.assertIsNone(v['metrics']['duration_ns']['value'])
            for name in ('workload_report.html','report_kernels.csv','report_views.csv','report_operators.csv',
                         'report_signatures.csv','report_validation.json','run_parameters.md',
                         'timeline/timeline_trace.json','timeline/timeline.html','associations/step_attribution.json'):
                self.assertTrue((out/name).is_file(),name)
            trace=json.loads((out/'timeline'/'timeline_trace.json').read_text(encoding='ascii'))
            self.assertTrue(json.dumps(trace,ensure_ascii=False).isascii())
            self.assertNotIn('https://', (out/'workload_report.html').read_text(encoding='utf-8'))
            self.assertEqual(hashlib.sha256((profile/'trace_view.json').read_bytes()).hexdigest(),before)
            from profiling_analyze.workload_report import refresh_gaps
            unchanged = (out/'report_kernels.csv').read_bytes()
            self.assertTrue(refresh_gaps(out)['passed'])
            refreshed = json.loads((out/'report_data.json').read_text(encoding='utf-8'))
            self.assertEqual(refreshed, data)
            self.assertEqual((out/'report_kernels.csv').read_bytes(), unchanged)
            self.assertIn('main_internal_gap_ns', (out/'report_views.csv').read_text(encoding='utf-8-sig'))
            self.assertIn('main→draft 阶段间隙', (out/'workload_report.html').read_text(encoding='utf-8'))
            self.assertFalse(list(out.glob('*.new')))

    def test_report_output_and_config_protection(self):
        with scratch_directory() as folder,redirect_stderr(io.StringIO()):
            root=Path(folder);profile,_=test_cli.PipelineTests().make_profile(root)
            for out in (profile,profile/'nested',root):
                with self.assertRaises(SystemExit):main(['report','--profile',str(profile),'--output',str(out)])
            bad=root/'bad.json';bad.write_text('{"schema_version":1}',encoding='utf-8')
            with self.assertRaises(SystemExit):
                main(['report','--profile',str(profile),'--output',str(root/'out'),'--hardware-config',str(bad)])
            self.assertFalse((root/'out').exists())
            (profile/'kernel_details.csv').unlink()
            with self.assertRaises(SystemExit):main(['report','--profile',str(profile),'--output',str(root/'out')])

    def test_canonical_artifact_reused_not_renumbered(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);profile,_=test_cli.PipelineTests().make_profile(root)
            main(['steps','--profile',str(profile),'--rank-id','custom','--output',str(root/'steps')])
            main(['report','--profile',str(profile),'--associations',str(root/'steps'/'step_attribution.json'),
                  '--output',str(root/'report')])
            a=json.loads((root/'steps'/'step_attribution.json').read_text(encoding='utf-8'))
            b=json.loads((root/'report'/'associations'/'step_attribution.json').read_text(encoding='utf-8'))
            self.assertEqual(a,b)
            self.assertEqual(json.loads((root/'report'/'report_data.json').read_text(encoding='utf-8'))['metadata']['rank_id'],'custom')


if __name__=='__main__':unittest.main()
