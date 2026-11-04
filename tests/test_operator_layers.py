import copy
import json
import re
import shutil
import subprocess
import unittest

from profiling_analyze.operator_layers import build_layer_samples, layer_definitions, partition_forward
from profiling_analyze.rank_operators import operator_samples, build_rank_operators, operator_statistics
from profiling_analyze.workload_html import _JS, _prepare


def fixture():
    model = dict(runtime_evidence=dict(source_authority='user_confirmed_runtime_tree',
        sources={key:dict(status='reviewed_source_match') for key in ('layer','dspark')},
        derived_config=dict(main_layer_count=2,dspark_layer_count=1)))
    rows = []
    def add(name, start, end, operator=True, stream='1', clock='device', forward=True):
        row = dict(name=name,start_ns=start,end_ns=end,operator=operator,stream_id=stream,
            clock_id=clock,source_event_id=str(len(rows)),owner='s1',scope='main',
            device_forward_ids=['f1'] if forward else [])
        rows.append(row)
        return row
    add('Embedding',1,5)
    for start in (10,50):
        for name,left,right in [('HcPre',0,1),('KvQuantSparseAttnSharedkv',2,5),('HcPost',8,9),
                                ('GapKernel',10,11),('HcPre',12,13),('MoeDistributeDispatchV3',14,16),
                                ('MoeDistributeCombineV3',17,19),('HcPost',20,21)]:
            add(name,start+left,start+right)
    add('DAVID_EVENT_WAIT',0,100,False,stream='2')
    def kernels():
        return [dict(source_event_id=r['source_event_id'],name=r['name'],duration_ns=r['end_ns']-r['start_ns'],status='matched') for r in rows if r['operator']]
    return model,rows,add,kernels


class OperatorLayerTests(unittest.TestCase):
    def test_whole_kernel_partition_and_wait_crossing_conserve_overall(self):
        model,rows,add,kernels=fixture()
        data=build_layer_samples(rows,kernels(),['s1'],model)
        self.assertEqual(data['forward_status'][0]['status'],'available')
        parts={s['partition']:s for s in data['samples'] if s['scope']=='main'}
        self.assertTrue(all(s['complete'] for s in parts.values()))
        self.assertEqual({o['name'] for o in parts['outside']['operators']},{'Embedding'})
        self.assertEqual(sum(s['matched_count'] for s in parts.values()),17)
        self.assertEqual(sum(o['duration_ns'] for s in parts.values() for o in s['operators']),sum(k['duration_ns'] for k in kernels()))
        self.assertIn('GapKernel',{o['name'] for o in parts['main:0']['operators']})
        self.assertEqual([d['module_layer_id'] for d in data['definitions']],[0,1,2])

    def test_crossing_kernel_missing_marker_clock_and_forward_are_unavailable(self):
        for failure in ('crossing','marker','clock','forward'):
            with self.subTest(failure=failure):
                model,rows,add,kernels=fixture()
                if failure=='crossing':add('Crossing',30,52)
                if failure=='marker':rows[1]['name']='Other'
                if failure=='clock':add('ForeignClock',15,17,clock='other')
                if failure=='forward':add('NoForward',15,17,forward=False)
                data=build_layer_samples(rows,kernels(),['s1'],model)
                self.assertTrue(all(not s['complete'] for s in data['samples'] if s['scope']=='main' and s['partition']!='outside'))
                self.assertEqual(sum(s['matched_count'] for s in data['samples'] if s['scope']=='main'),len(kernels()))

    def test_unreviewed_configuration_does_not_invent_layer_numbers(self):
        model,rows,add,kernels=fixture()
        model['runtime_evidence']['source_authority']='unconfirmed'
        self.assertEqual(layer_definitions(model),[])
        self.assertEqual(build_layer_samples(rows,kernels(),['s1'],model)['definitions'],[])

    def joined(self):
        model,rows,add,kernels=fixture()
        report=dict(metadata=dict(trace_digest='d',config_hash='c'),steps=[dict(step_id='s1')],
            samples=operator_samples(rows,kernels(),['s1']),layers=build_layer_samples(rows,kernels(),['s1'],model))
        second=copy.deepcopy(report)
        for sample in second['samples']+second['layers']['samples']:
            for op in sample['operators']:op['duration_ns']*=3
        overview=dict(rank_ids=['0','1'],sources=[dict(rank_id=r,trace_digest='d',config_hash='c') for r in ('0','1')],
            selection={},aligned_steps=[dict(step_id='global',rank_steps={'0':'s1','1':'s1'},excluded_from_overview=False),
                dict(step_id='FIRST',rank_steps={'0':'s1','1':'s1'},excluded_from_overview=True)])
        return build_rank_operators({'0':report,'1':second},overview),overview,report

    def test_layer_average_and_rank_mean_are_independent_and_exclude_outside(self):
        data,overview,report=self.joined()
        before=copy.deepcopy(data)
        specific=operator_statistics(data,overview,'main',layer='main:0')
        avg=operator_statistics(data,overview,'main',layer='average')
        self.assertEqual(avg['layer_divisor'],2)
        self.assertEqual(avg['operators'],specific['operators'])
        self.assertNotIn('Embedding',{o['name'] for o in avg['operators']})
        self.assertEqual(operator_statistics(data,overview,'main',layer='outside')['operators'][0]['total_ns'],16)
        self.assertTrue(all(o['mean_ns']==o['total_ns']/2 for o in avg['operators']))
        self.assertEqual(operator_statistics(data,overview,'main','FIRST',layer='average')['operators'],[])
        self.assertEqual(operator_statistics(data,overview,'main',layer='draft:0')['operators'],[])
        self.assertEqual(data,before)
        next(s for s in data['layers']['samples'] if s['rank_id']=='1' and s['scope']=='main' and s['partition']=='main:1')['complete']=False
        self.assertEqual(operator_statistics(data,overview,'main',layer='average')['rank_ids'],['0'])
        self.assertEqual(operator_statistics(data,overview,'main',layer='main:0')['rank_ids'],['0','1'])
        # A name observed in only one complete layer still uses all two layers.
        data,overview,_=self.joined()
        for sample in data['layers']['samples']:
            if sample['partition']=='main:0':
                sample['operators']=[o for o in sample['operators'] if o['name']!='GapKernel']
        rare=next(o for o in operator_statistics(data,overview,'main',layer='average')['operators'] if o['name']=='GapKernel')
        self.assertEqual((rare['total_ns'],rare['mean_ns'],rare['count']),(2,1,1))

    def test_reject_nonconserving_layer_cache_and_preserve_all_embedded_samples(self):
        data,overview,report=self.joined()
        report['layers']['samples'][0]['operators'][0]['duration_ns']+=1
        with self.assertRaisesRegex(ValueError,'conserve'):build_rank_operators({'0':report},overview)
        from tests.test_workload_html import fixture as html_fixture
        payload=html_fixture();payload['rank_operators']=data
        data['layers']['samples']*=100
        self.assertEqual(len(_prepare(payload)['rank_operators']['layers']['samples']),len(data['layers']['samples']))

    @unittest.skipUnless(shutil.which('node'),'Node.js unavailable')
    def test_frontend_layer_and_rank_aggregations_match_backend(self):
        data,overview,report=self.joined()
        cases=[]
        for scope in ('model','main','draft'):
            for layer in ('all','average','main:0','main:1','draft:0','outside'):
                for selection in ('overview','FIRST'):
                    result=operator_statistics(data,overview,scope,selection,layer)
                    cases.append(dict(scope=scope,layer=layer,selection=selection,expected=result))
        code=re.search(r'^const numeric=.*$',_JS,re.M)[0]+'\n'
        code+=_JS[_JS.index('function operatorRankStatistics('):_JS.index('function pareto(v,referenceOps)')]
        code+='\nconst data='+json.dumps(data)+',overview='+json.dumps(overview)+',cases='+json.dumps(cases)+';\n'
        code+='''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{};
for(const c of cases){
 const r=operatorRankStatistics(data,overview,c.scope,c.selection,['global','FIRST'],c.layer);
 assert.deepEqual(r.rank_ids,c.expected.rank_ids);assert.equal(r.layer_divisor,c.expected.layer_divisor);
 assert.deepEqual(r.operators.map(o=>[o.name,o.total_ns,o.mean_ns,o.count]),c.expected.operators.map(o=>[o.name,o.total_ns,o.mean_ns,o.count]));
}
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
