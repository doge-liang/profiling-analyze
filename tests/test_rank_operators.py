import copy
import csv
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from profiling_analyze.rank_operators import build_operator_report, build_rank_operators, operator_statistics
from profiling_analyze.workload_data import build_report
from profiling_analyze.workload_html import _JS, _prepare
from tests.support import scratch_directory
from tests.test_workload_data import fixture, digest, estimate, HARDWARE, FIELDS


class RankOperatorTests(unittest.TestCase):
    def test_matching_and_aggregation_equal_full_report_and_reject_duplicate_csv(self):
        events, model, kernels, add = fixture()
        add('first',1,4)
        add('A',102,6,step=1)
        add('A',112,3,step=1,scope='draft')
        add('B',116,2,step=1)
        digest(events,model)
        before=copy.deepcopy(model)
        with scratch_directory() as directory:
            path=Path(directory)/'kernel_details.csv'
            def write(rows):
                with path.open('w',encoding='utf-8',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
            write(kernels)
            full=build_report(events,model,path,hardware=HARDWARE,estimator=estimate)
            result=build_operator_report(events,model,path)
            index={(v['selection'],v['scope']):v for v in full['views']}
            for sample in result['samples']:
                expected=index[sample['step_id'],sample['scope']]['operators']
                self.assertEqual([(o['name'],o['count'],o['duration_ns']) for o in sample['operators']],[(o['name'],o['count'],o['duration_ns']) for o in expected])
            write(kernels+[kernels[-1]])
            bad=build_operator_report(events,model,path)
            sample=next(s for s in bad['samples'] if s['step_id'].endswith('001') and s['scope']=='model')
            self.assertFalse(sample['complete'])
            self.assertEqual(sample['matched_count'],2)
        self.assertEqual(model,before)

    def inputs(self):
        def sample(rank,sid,ops):
            return dict(rank_id=rank,step_id=sid,scope='model',complete=True,operators=[dict(name=n,duration_ns=t,count=c) for n,t,c in ops])
        data=dict(rank_ids=['a','b'],samples=[
            sample('a','a0',[('FIRST',999,1)]),sample('b','b0',[('FIRST',999,1)]),
            sample('a','a1',[('X',10,1)]),sample('b','b2',[('X',40,2)]),
            sample('a','a2',[('Y',20,1)]),sample('b','b3',[('X',30,3)])])
        overview=dict(selection={},aligned_steps=[
            dict(step_id='a0',rank_steps={'a':'a0','b':'b0'},excluded_from_overview=True),
            dict(step_id='a1',rank_steps={'a':'a1','b':'b2'},excluded_from_overview=False),
            dict(step_id='a2',rank_steps={'a':'a2','b':'b3'},excluded_from_overview=False)])
        return data,overview

    def test_mean_across_ranks_fixed_cohort_and_observed_absence(self):
        data,overview=self.inputs()
        before=copy.deepcopy(data)
        result=operator_statistics(data,overview,'model')
        x,y=result['operators']
        self.assertEqual((x['total_ns'],x['mean_ns'],x['count']),(80,40,6))
        self.assertEqual((y['total_ns'],y['mean_ns'],y['min_ns']),(20,10,0))
        self.assertEqual(y['rank_values']['b'],dict(duration_ns=0,count=0))
        self.assertEqual([o['cumulative_share_pct'] for o in result['operators']],[80,100])
        single=operator_statistics(data,overview,'model','a1')['operators'][0]
        self.assertEqual((single['total_ns'],single['mean_ns']),(50,25))
        self.assertEqual(operator_statistics(data,overview,'model','a0')['operators'],[])
        self.assertEqual(data,before)
        data['samples'][-1]['complete']=False
        partial=operator_statistics(data,overview,'model')
        self.assertEqual(partial['rank_ids'],['a'])
        self.assertEqual({o['rank_count'] for o in partial['operators']},{1})
        self.assertEqual([o['total_ns'] for o in partial['operators']],[20,10])

    def test_identity_duplicates_and_large_embedded_sample_set(self):
        overview=dict(rank_ids=['a'],sources=[dict(rank_id='a',trace_digest='d',config_hash='c')],aligned_steps=[])
        report=dict(metadata=dict(trace_digest='d',config_hash='c'),steps=[dict(step_id='a1')],samples=[dict(step_id='a1',scope='model',complete=True,expected_count=1,matched_count=1,operators=[dict(name='X',count=1,duration_ns=4)])])
        self.assertEqual(build_rank_operators({'a':report},overview)['available_rank_ids'],['a'])
        report['samples']*=2
        with self.assertRaises(ValueError):build_rank_operators({'a':report},overview)
        report['metadata']['trace_digest']='wrong'
        with self.assertRaises(ValueError):build_rank_operators({'a':report},overview)
        from tests.test_workload_html import fixture as html_fixture
        data=html_fixture()
        data['rank_operators']=dict(samples=[dict(step_id=str(i),operators=[]) for i in range(990)])
        self.assertEqual(len(_prepare(data)['rank_operators']['samples']),990)

    @unittest.skipUnless(shutil.which('node'),'Node.js unavailable')
    def test_actual_javascript_matches_backend_and_excludes_incomplete_ranks(self):
        data,overview=self.inputs()
        code=re.search(r'^const numeric=.*$',_JS,re.M)[0]+'\n'
        code+=_JS[_JS.index('function operatorRankStatistics('):_JS.index('function pareto(v,referenceOps)')]
        code+='\nconst data='+json.dumps(data)+',overview='+json.dumps(overview)+';\n'
        code+=r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{};
let r=operatorRankStatistics(data,overview,'model','overview',['a0','a1','a2']);
assert.equal(r.step_count,2);assert.deepEqual(r.operators.map(o=>[o.name,o.total_ns,o.mean_ns]),[['X',80,40],['Y',20,10]]);
assert.equal(r.operators[1].rank_values[1].duration_ns,0);
assert.equal(r.operators[1].cumulative_share_pct,100);
assert.equal(operatorRankStatistics(data,overview,'model','a0',['a0']).operators.length,0);
assert.equal(operatorRankStatistics(data,overview,'draft','overview',['a1','a2']).operators.length,0);
data.samples.pop();r=operatorRankStatistics(data,overview,'model','overview',['a1','a2']);
assert.deepEqual(r.rank_ids,['a']);assert.deepEqual(r.excluded_ranks,['b']);
assert.deepEqual(r.operators.map(o=>o.rank_count),[1,1]);
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
