import copy
import csv
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from profiling_analyze.rank_resources import build_resource_report, build_rank_resources, resource_statistics, resource_definitions
from profiling_analyze.workload_data import build_report
from profiling_analyze.workload_html import _JS, _prepare
from tests.support import scratch_directory
from tests.test_workload_data import fixture, digest, estimate, HARDWARE, FIELDS


class RankResourceTests(unittest.TestCase):
    def test_resource_builder_matches_full_report_and_preserves_members(self):
        events, model, kernels, add = fixture()
        add('gemm', 1, 4)
        add('gemm', 102, 6, step=1)
        add('draft', 112, 3, step=1, scope='draft')
        digest(events, model)
        before = copy.deepcopy(model)
        with scratch_directory() as directory:
            path = Path(directory)/'kernel_details.csv'
            with path.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(kernels)
            full = build_report(events, model, path, hardware=HARDWARE, estimator=estimate)
            with patch('profiling_analyze.rank_resources.ResourceEstimator', return_value=estimate):
                resource = build_resource_report(events, model, path, HARDWARE)
        self.assertEqual(model, before)
        full_views = {(v['selection'], v['scope']): v for v in full['views']}
        for view in resource['views']:
            expected = full_views[view['selection'], view['scope']]
            self.assertEqual(view['denominator_ns'], expected['denominator_ns'])
            for section in ('estimates', 'counters'):
                def strip_refs(value):
                    if isinstance(value, dict): return {k: strip_refs(v) for k,v in value.items() if k not in ('evidence',)}
                    if isinstance(value, list): return [strip_refs(v) for v in value]
                    return value
                self.assertEqual(strip_refs(view['resources'][section]), strip_refs(expected['resources'][section]))

    def inputs(self):
        definitions = [d for d in resource_definitions() if d['key'] in ('flops', 'compute_estimate_pct')]
        groups = [dict(step_id='a'+str(i), rank_steps={'a':'a'+str(i),'b':'b'+str(i)}, excluded_from_overview=i==0,
                       eligible=i!=0) for i in range(3)]
        samples = []
        for rank, values in [('a',[(999,999,1),(10,10,1),(30,30,3)]), ('b',[(999,999,1),(20,20,1),(60,60,3)])]:
            for i,(amount,percent,weight) in enumerate(values):
                samples.append(dict(rank_id=rank,step_id=rank+str(i),scope='model',metrics={
                    'flops':dict(value=amount), 'compute_estimate_pct':dict(value=percent,denominator_ns=weight)}))
        return dict(rank_ids=['a','b'],definitions=definitions,samples=samples), dict(aligned_steps=groups)

    def test_rank_sums_weighted_ratios_missing_and_same_selection(self):
        data, overview = self.inputs()
        result = resource_statistics(data, overview)['model']
        self.assertEqual(result['flops']['table'],dict(count=2,total=120,mean=60,max=80,min=40))
        self.assertEqual(result['compute_estimate_pct']['table'],dict(count=2,total=None,mean=37.5,max=50,min=25))
        self.assertEqual(result['compute_estimate_pct']['trend'][0]['mean'],15)
        data['samples'][-1]['metrics']['flops']['value'] = None
        result = resource_statistics(data, overview)['model']['flops']
        self.assertEqual(result['table']['count'],1)
        self.assertEqual(result['table']['total'],40)
        self.assertEqual(result['trend'][1]['count'],1)
        overview['aligned_steps'][1]['excluded_from_overview']=True
        self.assertEqual(resource_statistics(data,overview)['model']['flops']['table']['total'],30)

    def test_source_identity_is_required(self):
        overview = dict(rank_ids=['a'],sources=[dict(rank_id='a',trace_digest='original',config_hash='config')],aligned_steps=[])
        with self.assertRaises(ValueError):
            build_rank_resources({'a':dict(metadata=dict(trace_digest='other',config_hash='config'))}, overview)

    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
    def test_actual_javascript_matches_backend_statistics_and_filters(self):
        data, overview = self.inputs()
        overview.update(selection={}, rank_ids=data['rank_ids'])
        # An existing pipeline selection is truthy in JavaScript, including {}.
        payload=dict(rank_resources=data,rank_overview=overview)
        code = re.search(r'^const numeric=.*$',_JS,re.M)[0]+'\n'
        code += _JS[_JS.index('function summarizeRankValues('):_JS.index('function rankOverviewData(')]
        code += _JS[_JS.index('function resourceData('):_JS.index('function resourceTables(')]
        code += '\nconst D='+json.dumps(payload)+';\n'
        code += r'''
const assert=require('node:assert/strict'),obj=x=>x&&typeof x==='object'?x:{},array=x=>Array.isArray(x)?x:[];
const rankOverviewData=()=>D.rank_overview,chronological=['a0','a1','a2'].map(step_id=>({step_id})),state={scope:'model',selection:'overview'};
const v={selection:'overview',step_ids:['a0','a1','a2']},d=D.rank_resources.definitions.find(d=>d.key==='compute_estimate_pct');
let points=resourcePoints(v,d);assert.equal(points.length,2);
let table=resourceTableStatistics(points,d,D.rank_resources.rank_ids);
assert.equal(table.total,null);assert.equal(table.mean,37.5);assert.equal(table.max,50);
assert.equal(points[0].mean,15);assert.equal(points[1].max,60);
D.rank_resources.samples.at(-1).metrics.compute_estimate_pct.value=null;
table=resourceTableStatistics(resourcePoints(v,d),d,D.rank_resources.rank_ids);
assert.equal(table.count,1);assert.equal(table.mean,25);
state.selection='a0';assert.equal(resourcePoints({selection:'a0',step_ids:['a0']},d).length,0,'Excluded single step cannot bypass selection');
state.scope='draft';assert.equal(resourceTableStatistics(resourcePoints(v,d),d,D.rank_resources.rank_ids).count,0);
'''
        result = subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
