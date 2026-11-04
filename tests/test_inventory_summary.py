import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

from profiling_analyze.inventory import inventory
from profiling_analyze.summary import compact_summary, read_report
from profiling_analyze.__main__ import main
from tests.support import scratch_directory
from tests import test_cli, test_workload_data as workload


class InventorySummaryTests(unittest.TestCase):
    def test_inventory_is_bounded_and_never_claims_full_validation(self):
        with scratch_directory() as folder:
            root=Path(folder)
            profile,_=test_cli.PipelineTests().make_profile(root)
            before={p.name:p.read_bytes() for p in profile.iterdir()}
            with patch('profiling_analyze.io.load_trace',side_effect=AssertionError('full trace read')):
                result=inventory(root)
            self.assertEqual(result['candidate_count'],1)
            row=result['candidates'][0]
            self.assertEqual(row['capabilities']['steps']['status'],'input_files_present')
            self.assertEqual(row['capabilities']['stages']['status'],'needs_inputs')
            self.assertIsNone(row['event_count'])
            self.assertEqual(row['capture_completeness'],'not_checked')
            self.assertEqual({p.name:p.read_bytes() for p in profile.iterdir()},before)
            (profile/'kernel_details.csv').write_text('Name\nx\n',encoding='utf-8')
            self.assertIn('kernel_header_incomplete',inventory(root)['candidates'][0]['issues'])
            with self.assertRaises(ValueError):inventory(root,max_dirs=1)

    def report(self):
        events,model,kernels,add=workload.fixture()
        add('MatMul',0,2)
        for i in range(12):
            add('MatMul',100+i*3,2,step=1)
            kernels[-1]['Input Shapes']=str(i+1)+',4;4,8'
        return workload.WorkloadDataTests().build(events,model,kernels)

    def test_summary_keeps_metric_semantics_and_marks_bounded_evidence(self):
        report=self.report();before=copy.deepcopy(report)
        result=compact_summary(report,top=3)
        view=next(v for v in result['overview'] if v['scope']=='model')
        original=workload.view(report)
        self.assertEqual(view['hotspot_count'],12)
        self.assertEqual(len(view['hotspots']),3)
        self.assertTrue(view['hotspots_truncated'])
        for key,value in original['metrics'].items():
            for field in ('value','unit','formula','denominator','status'):
                self.assertEqual(view['metrics'][key][field],value[field])
        self.assertIsNone(view['metrics']['mfu_pct']['value'])
        self.assertNotIn('audit',result)
        self.assertEqual(report,before)
        with self.assertRaises(ValueError):compact_summary(report,top=0)

    def test_cli_index_reuse_inventory_and_saved_report_projection(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);profile,_=test_cli.PipelineTests().make_profile(root)
            self.assertEqual(main(['inventory','--profile',str(profile),'--output',str(root/'inventory')]),0)
            self.assertEqual(main(['index','--profile',str(profile),'--output',str(root/'index')]),0)
            self.assertEqual(main(['steps','--profile',str(profile),'--trace-index',str(root/'index'/'trace.sqlite3'),'--output',str(root/'steps')]),0)
            report=self.report();source=root/'report';source.mkdir()
            path=source/'report_data.json';path.write_text(json.dumps(report),encoding='utf-8')
            self.assertEqual(compact_summary(read_report(path)),compact_summary(report))
            self.assertEqual(main(['summary','--input',str(source),'--top','2','--output',str(root/'summary')]),0)
            result=json.loads((root/'summary'/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(result['references']['report'],str(path))
            self.assertEqual(len(next(v for v in result['overview'] if v['scope']=='model')['hotspots']),2)
            self.assertEqual(main(['diagnose','--input',str(source),'--output',str(root/'diagnose')]),0)
            candidates=json.loads((root/'diagnose'/'candidates.json').read_text(encoding='utf-8'))
            self.assertEqual(candidates['schema_version'],'profiling-analyze-candidates/1')
            self.assertEqual(candidates['source_report'],str(path))

    def test_report_reader_validates_discarded_tail_and_index_guard(self):
        with scratch_directory() as folder:
            root=Path(folder);path=root/'bad.json'
            path.write_text('{"schema_version":1,"metadata":{},"audit":[1,]}',encoding='utf-8')
            with self.assertRaises(ValueError):read_report(path)
