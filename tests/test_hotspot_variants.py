import copy
import json
import re
import shutil
import subprocess
import unittest

from profiling_analyze.rank_operators import operator_samples, operator_statistics
from profiling_analyze.variants import aggregate, identity
from profiling_analyze.workload_html import _JS, _prepare
from tests import test_workload_data as workload


class HotspotVariantTests(unittest.TestCase):
    def records(self):
        rows=[]
        for i,(shape,dtype,fmt,stream) in enumerate([('2,4','FP16','ND','1'),('4,4','FP16','ND','1'),
                ('2,4','BF16','ND','1'),('2,4','FP16','NZ','1'),('2,4','FP16','ND','2'),('','','','1')]):
            rows.append(dict(name='MatMul',duration_ns=(i+1)*10,source_event_id=str(i),status='matched',
                raw={'Input Shapes':shape,'Input Data Types':dtype,'Input Formats':fmt,'Stream ID':stream}))
        return rows

    def test_name_shape_dtype_format_and_unknowns_are_distinct_but_stream_is_not(self):
        records=self.records();groups=aggregate(records)
        self.assertEqual(len(groups),5)
        self.assertEqual(sum(r['duration_ns'] for r in groups),210)
        combined=next(r for r in groups if r['count']==2)
        self.assertEqual(combined['source_event_ids'],['0','4'])
        self.assertEqual(combined['duration_ns'],60)
        self.assertTrue(next(r for r in groups if r['input_shapes']=='')['missing_signature_fields'])

    def test_rank_and_browser_keep_variants_and_totals(self):
        records=self.records()
        rows=[dict(owner='s1',scope='main',operator=True,source_event_id=r['source_event_id']) for r in records]
        samples=operator_samples(rows,records,['s1'])
        data=dict(rank_ids=['a','b'],samples=[dict(s,rank_id=r) for r in ('a','b') for s in samples])
        overview=dict(selection={},aligned_steps=[dict(step_id='s1',rank_steps={'a':'s1','b':'s1'},excluded_from_overview=False)])
        result=operator_statistics(data,overview,'model')
        self.assertEqual(len(result['operators']),5)
        self.assertEqual(sum(r['total_ns'] for r in result['operators']),420)
        if shutil.which('node'):
            code=re.search(r'^const numeric=.*$',_JS,re.M)[0]+'\n'
            code+=_JS[_JS.index('function operatorRankStatistics('):_JS.index('function pareto(v,referenceOps)')]
            code+='\nconst array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==="object"?x:{};\n'
            code+='const r=operatorRankStatistics('+json.dumps(data)+','+json.dumps(overview)+',"model","overview",["s1"]);console.log(JSON.stringify(r.operators));'
            proc=subprocess.run([shutil.which('node')],input=code,text=True,capture_output=True,timeout=15)
            self.assertEqual(proc.returncode,0,proc.stderr)
            actual=json.loads(proc.stdout)
            self.assertEqual([(identity(r),r['total_ns'],r['count']) for r in actual],
                             [(identity(r),r['total_ns'],r['count']) for r in result['operators']])

    def test_single_report_and_html_keep_full_variant_rows(self):
        events,model,kernels,add=workload.fixture()
        add('MatMul',0,5)
        add('MatMul',100,10,step=1)
        add('MatMul',115,20,step=1)
        kernels[-1]['Input Shapes']='8,4;4,8'
        report=workload.WorkloadDataTests().build(events,model,kernels)
        selected=workload.view(report)
        self.assertEqual(len(selected['operators']),1)
        self.assertEqual(len(selected['hotspots']),2)
        self.assertEqual(sum(r['duration_ns'] for r in selected['hotspots']),30000)
        prepared=_prepare(report)
        visible=workload.view(prepared)['hotspots']
        self.assertEqual([r['variant_id'] for r in visible],[r['variant_id'] for r in selected['hotspots']])
        report['rank_operators']=dict(samples=[dict(operators=copy.deepcopy(selected['hotspots']))])
        self.assertEqual(_prepare(report)['rank_operators']['samples'][0]['operators'][0]['input_shapes'],selected['hotspots'][0]['input_shapes'])
