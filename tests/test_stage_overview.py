import copy
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from profiling_analyze.stage_overview_html import STAGE_OVERVIEW_JS
from profiling_analyze.workload_html import _JS, render_report
from profiling_analyze.rank_overview import build_rank_overview
from tests import test_workload_html, test_rank_overview
from tests.support import scratch_directory


class StageOverviewTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_scoped_free_clips_only_verified_same_clock_window(self):
        from profiling_analyze.supplementary_html import SUPPLEMENTARY_JS
        code=SUPPLEMENTARY_JS+r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{};
const base=1000000000000000000n,str=n=>String(base+BigInt(n));
const coverage={coverage_verified:true,samples:[{step_id:'s',clock_id:'device',duration_ns:100,window_start_ns:str(0),window_end_ns:str(1000),intervals:[{start_ns:str(100),end_ns:str(200)}]}]};
const D={supplementary_reports:[{rank_id:'r',device_coverage:coverage}]};
const detail={step_id:'s',clock_id:'device',start_ns:str(150),end_ns:str(180)};
assert.equal(supplementaryScopedFree('r',detail),30);
detail.clock_id='other';assert.equal(supplementaryScopedFree('r',detail),null);
detail.clock_id='device';detail.end_ns=str(1001);assert.equal(supplementaryScopedFree('r',detail),null);
detail.end_ns=str(180);coverage.coverage_verified=false;assert.equal(supplementaryScopedFree('r',detail),null);
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_stage_cohorts_preserve_unknowns_and_do_not_mix_forward_spans(self):
        reports,mapping=test_rank_overview.RankOverviewTests().inputs()
        for report in reports.values():report['drilldown']={'phase_samples':[]}
        for sid,ns in [('a:execute:001',2),('a:execute:002',3)]:
            reports['card0']['drilldown']['phase_samples'].extend([
                dict(step_id=sid,side='host',stage='dispatch',duration_ns=ns,status='partial'),
                dict(step_id=sid,side='host',stage='tokenizer',duration_ns=99,status='available',scope='request'),
                dict(step_id=sid,side='host',stage='input_prepare',duration_ns=0,status='available')])
        reports['card1']['drilldown']['phase_samples']=[dict(step_id='b:execute:001',side='host',stage='dispatch',duration_ns=10,status='partial')]
        data=copy.deepcopy(reports['card0']);data['rank_overview']=build_rank_overview(reports,mapping,'card0')
        data['rank_timing_reports']=[dict(rank_id=rank,**report) for rank,report in reports.items()]
        code=re.search(r'^const numeric=.*$',_JS,re.M)[0]+'\n'
        code+=_JS[_JS.index('function summarizeRankValues('):_JS.index('function overviewDefinitions(){')]
        code+='\n'+STAGE_OVERVIEW_JS+'\nconst D='+json.dumps(data)+';\n'
        code+=r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{},value=x=>numeric(x?.value);
const meta=D.metadata,chronological=D.steps,views=D.views,firstId=meta.first_step_id,state={scope:'draft'};
const v={selection:'overview',step_ids:D.steps.map(s=>s.step_id)},before=JSON.stringify(D);
let stats=rankTableStatistics(stageOverviewSamples(v,'host_dispatch_ns'));
assert.deepEqual([stats.count,stats.total,stats.stepMean],[1,5,2.5]);
assert.equal(rankTableStatistics(stageOverviewSamples(v,'host_tokenizer_ns')).count,0);
assert.equal(rankTableStatistics(stageOverviewSamples(v,'host_input_prepare_ns')).stepMean,0);
assert.equal(rankTableStatistics(stageOverviewSamples(v,'npu_free_ns')).mean,null);
assert.equal(rankTableStatistics(stageOverviewSamples(v,'npu_target_ns')).stepMean,25);
assert.equal(JSON.stringify(D),before);
D.rank_timing_reports[0].drilldown.phase_samples.push(...['a:execute:001','a:execute:002'].map((step_id,i)=>({step_id,side:'npu',stage:'target',duration_ns:4+i*2,status:'available'})));
stats=rankTableStatistics(stageOverviewSamples(v,'npu_target_ns'));
assert.deepEqual([stats.count,stats.total,stats.stepMean],[1,10,5]);
// Finalized supplemental stages must override an earlier copied drilldown.
globalThis.supplementaryFor=rank=>rank==='card0'?{phase_samples:
 ['a:execute:001','a:execute:002'].map((step_id,i)=>({step_id,side:'npu',stage:'free',duration_ns:7+i*2,status:'available'}))}:{};
stats=rankTableStatistics(stageOverviewSamples(v,'npu_free_ns'));
assert.deepEqual([stats.count,stats.total,stats.stepMean],[1,16,8]);
assert.equal(D.rank_timing_reports[0].drilldown.phase_samples.some(s=>s.stage==='free'),false);
'''
        with scratch_directory() as directory:
            script=Path(directory)/'stage-overview-test.js'
            script.write_text(code,encoding='utf-8')
            result=subprocess.run([shutil.which('node'),str(script)],capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)


class StageOverviewBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_workload_html.WorkloadHtmlBrowserTests.setUpClass()
        cls.executable=test_workload_html.WorkloadHtmlBrowserTests.executable
        cls.playwright_factory=staticmethod(test_workload_html.WorkloadHtmlBrowserTests.playwright_factory)

    def test_requested_names_grouping_trends_and_preserved_technical_metrics(self):
        data=test_workload_html.fixture()
        data['drilldown']={'phase_samples':[
            dict(step_id=test_workload_html.SECOND,side='host',stage='dispatch',duration_ns=400000,status='partial'),
            dict(step_id=test_workload_html.SECOND,side='host',stage='tokenizer',duration_ns=9000000,status='available',scope='request')]}
        before=copy.deepcopy(data)
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder)
            self.assertEqual(data,before)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('#overview-statistics [data-metric]')
                expected=['Tokenizer','输入准备','算子下发','输出返回','Detokenizer','Target 模型执行时间','Draft 模型执行时间','Sampling/Verify 时间','Input Prepare 时间','Free 时间']
                self.assertEqual(page.locator('#overview-statistics .operator-button').all_text_contents(),expected)
                self.assertEqual(page.locator('#overview-statistics .overview-stage-group').all_text_contents(),['Host 侧耗时','NPU侧耗时统计'])
                self.assertEqual(page.locator('#overview-trend-metric option').all_text_contents(),expected)
                self.assertEqual(page.locator('#overview-statistics [data-metric=host_dispatch_ns] td').nth(1).inner_text(),'0.4')
                self.assertEqual(page.locator('#overview-statistics [data-metric=npu_target_ns]').get_attribute('data-step-mean-ns'),'2100000')
                for key in ['host_tokenizer_ns','host_output_return_ns','npu_free_ns','npu_sampling_verify_ns']:
                    self.assertEqual(page.locator('#overview-statistics [data-metric='+key+'] td').nth(1).inner_text(),'')
                page.locator('#overview-statistics [data-metric=host_dispatch_ns] button').click()
                self.assertEqual(page.locator('#overview-trend-metric').input_value(),'host_dispatch_ns')
                self.assertEqual(page.locator('#overview-trend-chart [data-statistic=mean]').get_attribute('data-value-ns'),'400000')
                page.select_option('#overview-trend-metric','npu_free_ns')
                self.assertEqual(page.locator('#overview-trend-chart svg').count(),0)
                self.assertIn('缺少该阶段',page.locator('#overview-trend-chart').inner_text())
                self.assertIn('设备活动时间',page.locator('#technical-overview-statistics').text_content())
                self.assertEqual(page.locator('main > section').count(),4)
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()
