import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from profiling_analyze.device_overview import period_record,distribution,summarize_range,ActivityPrefix,build_records,METRICS
from profiling_analyze.device_overview_html import OVERVIEW_JS
from tests.support import scratch_directory


def cycle(n=0,offset=0):
    def phase(stage,spans):return dict(stage=stage,intervals=spans)
    return dict(cycle_id=f'0:device-cycle:{n:03d}',ordinal=n,first=n==0,start_ns=str(offset),end_ns=str(offset+100),
        span_ns=100,active_window_ns=90,free_ns=10,owned_active_ns=85,
        target=dict(start_ns=offset+5,span_ns=50),draft=dict(start_ns=offset+45,span_ns=35),
        phases=[phase('target_forward',[[0,50]]),phase('target_graph_aux',[[20,60]]),phase('draft_forward',[[40,80]]),
                phase('sampling_verify',[[80,85]]),phase('other_activity_in_window',[[90,95]]),phase('free',[[85,90],[95,100]])])


class OverviewTests(unittest.TestCase):
    def test_phase_union_and_concurrency_do_not_add_forward_and_aux(self):
        c=cycle();before=copy.deepcopy(c);record=period_record('0',c)
        self.assertEqual(record['metrics']['target'],60)
        self.assertEqual(record['metrics']['draft'],40)
        self.assertEqual(record['metrics']['overlap'],20)
        self.assertIsNone(record['metrics']['input'])
        self.assertEqual(record['metrics']['free'],10)
        self.assertEqual(c,before)

    def test_continuous_free_includes_between_period_activity(self):
        with scratch_directory() as tmp:
            out=Path(tmp);p=out/'ranks/0';p.mkdir(parents=True)
            with (p/'device_events.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['task_type','start_ns','end_ns'])
                for a,b in [(0,85),(90,95),(110,115),(120,205),(210,215)]:w.writerow(['AI_CORE',a,b])
            report={'ranks':[dict(rank_id='0',stats={'cycles':[cycle(),cycle(1,120)]})]}
            data=build_records(report,out)
            s=summarize_range(data['records'],['0'],0,1,False)
            self.assertEqual(s['continuous'][0]['free_ns'],35)
            self.assertEqual(s['metrics']['free']['mean'],10)
            self.assertEqual(s['cadence']['mean'],120)
            self.assertEqual(data,build_records(report,out))

    def test_sample_weighting_quantiles_missing_and_no_cross_gap_cadence(self):
        records=[period_record('0',cycle(1,120)),period_record('0',cycle(3,360)),period_record('1',cycle(1,120))]
        for r,value in zip(records,[100,10,10]):r['metrics']['target']=value
        s=summarize_range(records,['0','1'],1,3,True)
        self.assertEqual(s['metrics']['target']['mean'],40)
        self.assertEqual(s['cadence']['count'],0)
        self.assertEqual(s['metrics']['input']['count'],0)
        self.assertIsNone(s['metrics']['input']['mean'])
        self.assertIsNone(s['metrics']['input']['time_share_percent'])
        d=distribution([dict(rank_id='0',cycle_id=str(i),value=v) for i,v in enumerate([10,20,40,80])])
        self.assertEqual(d['p50'],30);self.assertAlmostEqual(d['p95'],74)
        self.assertIsNone(distribution([])['mean'])
        self.assertIsNone(distribution([dict(rank_id='0',cycle_id='x',value=0)])['cv_percent'])

    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_browser_range_statistics_match_python(self):
        records=[period_record(str(rank),cycle(n,1793064212797107387+n*120)) for rank in (0,8) for n in range(4)]
        for r in records:r.update(active_prefix_start_ns=r['ordinal']*90,active_prefix_end_ns=r['ordinal']*90+90)
        expected=summarize_range(records,['0','8'],0,3,True)
        code=OVERVIEW_JS+'\nconsole.log(JSON.stringify(computeOverview('+json.dumps(records)+', ["0","8"],0,3,true,'+json.dumps(METRICS)+')));'
        p=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        actual=json.loads(p.stdout)
        for key in ('sample_count','rank_count','continuous','continuous_rank_count','continuous_free_percent','known_activity_percent'):
            self.assertEqual(actual[key],expected[key])
        for key in expected['metrics']:
            for field in ('count','rank_count','mean','p50','p95','min','max','stddev','cv_percent','time_share_percent'):
                a,b=actual['metrics'][key][field],expected['metrics'][key][field]
                if b is None:self.assertIsNone(a)
                else:self.assertAlmostEqual(a,b,places=8)
