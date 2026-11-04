import shutil
import subprocess
import unittest
import copy
import json
from profiling_analyze.phase_trace_html import TRACE_JS
from profiling_analyze.sync_html import SYNC_JS
from profiling_analyze.dp_sync import attach_dp_sync
from profiling_analyze.report_structure import phase_catalog
from profiling_analyze.workload_html import render_report
from profiling_analyze.rank_overview import build_rank_overview
from tests import test_workload_html
from tests.support import scratch_directory


@unittest.skipUnless(shutil.which('node'), 'Node unavailable')
class PhaseTraceTests(unittest.TestCase):
    def test_sync_identity_links_control_role_guides_without_time_matching(self):
        code=SYNC_JS+TRACE_JS+r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{},structureDetail=r=>r.drilldown;
const report={drilldown:{steps:[{step_id:'s',scope:'main',host_sync_event_id:'tm',clock_id:'npu',start_ns:'100',end_ns:'140'},
 {step_id:'s',scope:'draft',host_sync_event_id:'td',clock_id:'npu',start_ns:'150',end_ns:'180'}],dp_sync:{step_pairs:[{step_id:'s',status:'available'}],anchors:[
 {step_id:'s',role:'main',source_event_id:'tm',start_ns:'1000001',end_ns:'1000011',status:'available'},
 {step_id:'s',role:'draft',source_event_id:'td',start_ns:'1000020',end_ns:'1000030',status:'available'}]}}};
const ids=new Set(['s']),before=JSON.stringify(report),groups=[];
assert.equal(attachTraceRoleGuides(report,['s'],groups).length,2);
assert.equal(groups.find(g=>g.side==='host').start,1000001n);
assert.equal(groups.find(g=>g.side==='npu').start,100n);
assert.equal(groups.find(g=>g.side==='npu').guideRows[0].events[0].a,100n);
assert(groups.every(g=>g.events.length===0)); // Guides do not become measured activities.
assert.equal(JSON.stringify(report),before);
assert.equal(syncRoleBindings(report,new Set(['other'])).length,0);
report.drilldown.steps[0].host_sync_event_id='wrong';assert.deepEqual(syncRoleBindings(report,ids).map(b=>b.role),['draft']);
report.drilldown.dp_sync.anchors.push({...report.drilldown.dp_sync.anchors[1]});assert.equal(syncRoleBindings(report,ids).length,0);
report.drilldown.dp_sync.anchors.pop();report.drilldown.dp_sync.step_pairs[0].status='unavailable';assert.equal(syncRoleBindings(report,ids).length,0);
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_exact_intervals_clocks_unclassified_activity_and_overlap_tracks(self):
        code=TRACE_JS+r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],fmt=(x,d)=>Number(x).toLocaleString('en-US',{maximumFractionDigits:d});
const obj=x=>x&&typeof x==='object'?x:{},D={test_conditions:{speculation:{enabled:false}}};
assert.equal(traceDraftDisabled({drilldown:{steps:[]}},'s'),true);
assert.equal(traceDraftDisabled({drilldown:{steps:[{step_id:'s',scope:'draft',duration_ns:3}]}},'s'),false);
const base=1000000000000000000n,stamp=n=>String(base+BigInt(n));
const sample=(side,stage,a,b,clock='npu0')=>({side,stage,status:'partial',duration_ns:b-a,clock_id:clock,intervals:[{start_ns:stamp(a),end_ns:stamp(b),stream_id:'1',pid:7,tid:8}]});
const samples=[sample('host','input_prepare',2,8),sample('npu','target',10,30),sample('npu','draft',50,60),sample('npu','target',15,25,'npu1')];
samples.push({...sample('npu','free',30,50),status:'available',window_start_ns:stamp(0),window_end_ns:stamp(100)});
samples.push({...sample('host','tokenizer',0,100),scope:'request'});
samples.push({...sample('npu','free',0,100,'unknown'),duration_ns:null,status:'unavailable'});
const before=JSON.stringify(samples),groups=phaseTraceGroups(samples);
assert.equal(groups.length,3);assert.equal(groups[0].side,'host');
assert.equal(groups[0].observed.has('tokenizer'),false);
const npu=groups.find(g=>g.clock==='npu0');
assert.equal(npu.start,base);assert.equal(npu.end,base+100n);
assert.deepEqual(npu.events.filter(e=>e.stage==='unclassified').map(e=>[e.a-base,e.b-base]),[[0n,10n],[60n,100n]]);
assert.equal(groups.find(g=>g.clock==='npu1').events.length,1);
assert.equal(JSON.stringify(samples),before);
const tracks=tracePack([{a:0n,b:10n},{a:5n,b:12n},{a:10n,b:20n}]);
assert.deepEqual(tracks.map(t=>t.length),[2,1]);
assert.deepEqual(traceComplement(0n,10n,[[2n,4n],[3n,6n],[9n,12n]]),[[0n,2n],[6n,9n]]);
const range=traceTimeScale([{start:base,end:base+93791900n},{start:base+1000n,end:base+86422500n}],1,0);
assert(range.extent>=93791900n);assert.equal(range.offset,0n);assert.equal(range.window,range.extent);
const zoomed=traceTimeScale([{start:base,end:base+93791900n},{start:base+1000n,end:base+86422500n}],8,1);
assert.equal(zoomed.extent,range.extent);assert.equal(zoomed.offset+zoomed.window,range.extent);
const tiny=[{a:base+1n,b:base+2n},{a:base+3n,b:base+4n},{a:base+7n,b:base+8n}];
const labels=traceDurationLabels(tiny,base,base+1000n,930);
assert.equal(labels.labels.length,3);assert(labels.labels.every(l=>!l.inside&&l.text==='1 ns'&&l.w<1));
for(const a of labels.labels)for(const b of labels.labels)if(a!==b&&a.level===b.level)assert(a.boxX+a.labelWidth+8<=b.boxX||b.boxX+b.labelWidth+8<=a.boxX);
const clipped=traceDurationLabels([{a:base,b:base+10000000n}],base+1000n,base+1000000n,930);
assert.equal(clipped.labels[0].text,'全段 10 ms');
assert.equal(traceDuration(11510n),'11.51 µs');
assert.equal(traceTimeScale([],1,0),null);
const stageOverviewCatalog=[['','','','npu','target'],['','','','npu','draft'],['','','','npu','free'],['','','','npu','sampling_verify']];
const summary=npuPhaseSummary({events:[{stage:'target',a:base,b:base+10n},{stage:'target',a:base+5n,b:base+20n},{stage:'draft',a:base+10n,b:base+15n}],observed:new Set(['target','draft','free'])});
assert.equal(summary.find(r=>r.stage==='target').duration,20n); // Parallel streams are a union, not a sum.
assert.equal(summary.find(r=>r.stage==='target').memberCount,2);
assert.equal(summary.find(r=>r.stage==='draft').duration,5n); // Cross-stage overlap stays independent.
assert.equal(summary.find(r=>r.stage==='free').duration,0n);
assert.equal(summary.find(r=>r.stage==='sampling_verify').duration,null);
assert.deepEqual(summary.find(r=>r.stage==='target').intervals,[[base,base+20n]]);
const separated=npuPhaseSummary({events:[{stage:'target',a:base+2n,b:base+4n},{stage:'target',a:base+7n,b:base+9n},{stage:'draft',a:base,b:base+1n}],observed:new Set(['target','draft'])});
assert.deepEqual(separated.find(r=>r.stage==='target').intervals,[[base+2n,base+4n],[base+7n,base+9n]]);
assert.equal(separated[0].stage,'draft'); // Rows follow observed first occurrence, not model-name order.
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)


def range_fixture():
    data=test_workload_html.fixture()
    data['metadata'].update(config_hash='same',trace_digest='rank0-digest')
    template=copy.deepcopy(data)
    data['steps']=[];data['views']=[]
    drill=dict(steps=[],calls=[],phase_catalog=phase_catalog(),phase_samples=[],
               dp_sync=dict(anchors=[],step_pairs=[],observed_counts=dict(main=4,draft=4)))
    for index in range(4):
        sid=f'rank0:execute:{index:03}'
        ns=(index+1)*1_000_000
        start=test_workload_html.ORIGIN+index*10_000_000
        step=copy.deepcopy(template['steps'][1])
        step.update(step_id=sid,is_first=index==0,host_duration_ns=ns*3)
        data['steps'].append(step)
        for scope in ('model','main','draft'):
            view=copy.deepcopy(next(v for v in template['views'] if v['selection']==test_workload_html.SECOND and v['scope']==scope))
            view.update(selection=sid,step_ids=[sid])
            view['metrics']['duration_ns']['value']=ns*2
            data['views'].append(view)
            drill['steps'].append(dict(step_id=sid,scope=scope,duration_ns=ns*2,clock_id='device0',
                start_ns=str(start),end_ns=str(start+ns*2)))
        for side,stage,duration in [('npu','target',ns),('host','dispatch',ns//10)]:
            drill['phase_samples'].append(dict(step_id=sid,side=side,stage=stage,status='available',duration_ns=duration,
                clock_id='device0' if side=='npu' else 'rank_local_host_raw',
                intervals=[dict(start_ns=str(start),end_ns=str(start+duration),stream_id='1',pid=1,tid=2)]))
        for role in ('main','draft'):
            drill['dp_sync']['anchors'].append(dict(step_id=sid,role=role,status='available',
                start_ns=str(start),end_ns=str(start+ns//4),duration_ns=ns//4,all_reduce_ns=ns//8,wait_ns=ns//16,source_event_id=sid+role))
        drill['dp_sync']['step_pairs'].append(dict(step_id=sid,status='available'))
    data['metadata']['overview_step_ids']=[s['step_id'] for s in data['steps'][1:]]
    for scope in ('model','main','draft'):
        view=copy.deepcopy(next(v for v in template['views'] if v['selection']=='overview' and v['scope']==scope))
        view['step_ids']=list(data['metadata']['overview_step_ids'])
        data['views'].append(view)
    data['drilldown']=drill
    attach_dp_sync(drill,drill['dp_sync'])
    second=json.loads(json.dumps(data).replace('rank0','rank1'))
    mapping=dict(evidence='explicit test mapping',groups=[dict(step_id=s['step_id'],rank_steps={
        'rank0':s['step_id'],'rank1':s['step_id'].replace('rank0','rank1')}) for s in data['steps']])
    data['rank_overview']=build_rank_overview({'rank0':data,'rank1':second},mapping,'rank0')
    data['rank_timing_reports']=[dict(rank_id=rank,steps=r['steps'],views=r['views'],drilldown=r['drilldown']) for rank,r in [('rank0',data),('rank1',second)]]
    data['rank_timing_reports'].append(dict(rank_id='empty',steps=[],views=[],drilldown=dict(phase_catalog=phase_catalog())))
    return data


class PhaseTraceRangeBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_workload_html.WorkloadHtmlBrowserTests.setUpClass()
        cls.executable=test_workload_html.WorkloadHtmlBrowserTests.executable
        cls.playwright_factory=staticmethod(test_workload_html.WorkloadHtmlBrowserTests.playwright_factory)

    def test_one_and_multiple_steps_always_average_ranks_without_changing_details(self):
        data=range_fixture()
        for sample in data['rank_timing_reports'][1]['drilldown']['phase_samples']:
            sample['duration_ns']*=3
            for interval in sample['intervals']:interval['end_ns']=str(int(interval['start_ns'])+sample['duration_ns'])
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder);browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('#overview-pipeline-phases svg')
                sid=lambda i:f'rank0:execute:{i:03}'
                start,end='#phase-trace-start','#phase-trace-end'
                mean=lambda:page.locator('#overview-pipeline-phases .mean-stage-bar[data-metric=npu_target_ns]')
                self.assertEqual(mean().get_attribute('data-duration-ns'),'6000000')
                self.assertEqual(page.locator('#overview-pipeline-phases svg').count(),2)
                self.assertEqual(page.locator('#pipeline-rank, #overview .trace-role-guide, #overview #dp-sync-method').count(),0)
                rank=page.locator('#rank-step-summary').inner_html();detail=page.locator('#rank-step-breakdown').inner_html()
                page.select_option(end,sid(2));self.assertEqual(mean().get_attribute('data-duration-ns'),'5000000')
                page.select_option(start,sid(2));self.assertEqual(mean().get_attribute('data-duration-ns'),'6000000')
                self.assertEqual(page.locator('#overview-pipeline-phases .npu-stage-trace').count(),0)
                page.select_option('#detail-rank','rank1');self.assertEqual(mean().get_attribute('data-duration-ns'),'6000000')
                page.select_option('#detail-rank','rank0')
                page.select_option(end,sid(3));self.assertEqual(mean().get_attribute('data-duration-ns'),'7000000')
                self.assertEqual(page.locator('#rank-step-summary').inner_html(),rank)
                self.assertEqual(page.locator('#rank-step-breakdown').inner_html(),detail)
                page.reload();page.wait_for_selector('#overview-pipeline-phases svg')
                self.assertEqual(mean().get_attribute('data-duration-ns'),'7000000')
                self.assertEqual(page.locator(start).input_value(),sid(2));self.assertEqual(page.locator(end).input_value(),sid(3))
                self.assertEqual(page.locator('#rank-step-breakdown tbody tr').count(),5)
                self.assertEqual(errors,[])
            finally:browser.close()

    def test_missing_phase_boundaries_keep_totals_in_one_npu_chart(self):
        data=range_fixture()
        for report in data['rank_timing_reports'][:2]:
            for index,step in enumerate(report['steps']):
                start=test_workload_html.ORIGIN+index*10_000_000
                report['drilldown']['phase_samples'].append(dict(step_id=step['step_id'],side='npu',stage='free',status='available',duration_ns=2_000_000,
                    clock_id='device0',window_start_ns=str(start),window_end_ns=str(start+20_000_000),intervals=[dict(start_ns=str(start+15_000_000),end_ns=str(start+17_000_000))]))
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder);browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('.mean-stage-bar[data-metric=npu_free_ns]')
                self.assertEqual(page.locator('#overview-pipeline-phases > .phase-trace-clock').count(),2)
                self.assertEqual(page.locator('#overview-pipeline-phases > .phase-trace-clock[data-side=npu]').count(),1)
                for metric in ['npu_free_ns','npu_unclassified_ns']:
                    bar=page.locator('.mean-stage-bar[data-metric='+metric+']')
                    self.assertEqual(bar.get_attribute('data-layout'),'independent')
                    self.assertEqual(bar.get_attribute('data-mean-start-ns'),'0')
                    self.assertEqual(bar.evaluate('(e)=>e.closest("svg").dataset.chart'),'npu-unsplit-stage-durations')
                    self.assertEqual(bar.evaluate('(e)=>e.closest(".phase-trace-clock").dataset.side'),'npu')
                    self.assertTrue(bar.evaluate('(e)=>e.closest(".phase-trace-clock").querySelector("[data-metric=npu_target_ns]")!==null'))
                    self.assertEqual(page.locator('svg[data-chart=mean-stage-timeline] [data-metric='+metric+']').count(),0)
                self.assertEqual(page.locator('.mean-stage-bar[data-metric=npu_free_ns]').get_attribute('data-duration-ns'),'2000000')
                self.assertEqual(page.locator('.mean-stage-bar[data-metric=npu_unclassified_ns]').get_attribute('data-duration-ns'),'15000000')
                page.select_option('#phase-trace-end','rank0:execute:001')
                self.assertEqual(page.locator('.mean-stage-bar[data-metric=npu_free_ns]').get_attribute('data-mean-start-ns'),'0')
                self.assertEqual(page.locator('.mean-stage-bar[data-metric=npu_unclassified_ns]').get_attribute('data-duration-ns'),'16000000')
            finally:browser.close()

    def test_mean_timebars_preserve_missing_and_measured_zero(self):
        data=range_fixture()
        for report in data['rank_timing_reports'][:2]:
            for sample in report['drilldown']['phase_samples']:
                if sample['stage']=='dispatch':sample['duration_ns']=0
                if report['rank_id']=='rank1' and sample['stage']=='target' and sample['step_id'].endswith('002'):
                    sample.update(duration_ns=None,status='unavailable')
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder);browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('.mean-stage-duration')
                target=page.locator('#overview-pipeline-phases .mean-stage-duration[data-metric=npu_target_ns]')
                self.assertEqual(target.get_attribute('data-mean-ns'),'3000000')
                self.assertEqual(target.get_attribute('data-valid-ranks'),'1')
                self.assertEqual(page.locator('.mean-stage-duration[data-metric=host_dispatch_ns]').get_attribute('data-mean-ns'),'0')
                self.assertEqual(page.locator('.mean-stage-duration[data-metric=host_tokenizer_ns]').get_attribute('data-mean-ns'),'')
            finally:browser.close()

    def test_role_guides_select_exact_rank_step_and_model(self):
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(range_fixture(),folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('.trace-role-guide',state='attached');page.locator('#rank-phase-trace > summary').click();page.select_option('#rank-detail-step','rank0:execute:002')
                self.assertEqual(page.locator('.trace-role-guide[data-side=npu]').count(),3)
                self.assertEqual(page.locator('.trace-role-guide[data-side=host]').count(),3)
                self.assertEqual(page.get_by_role('heading',name='Host 角色定位锚点').count(),0)
                for side,role in [('host','draft'),('npu','main'),('npu','model')]:
                    guide=page.locator(f'.trace-role-guide[data-side={side}][data-model-role={role}][data-step-id="rank0:execute:002"]')
                    guide.press('Enter')
                    self.assertEqual(page.locator('#detail-step').input_value(),'rank0:execute:002')
                    self.assertEqual(page.locator('#detail-scope').input_value(),role)
                    self.assertEqual(page.locator('#rank-step-table tbody tr').count(),1)
                    self.assertIn('rank0:execute:002',page.locator('#rank-step-breakdown').text_content())
                self.assertEqual(page.locator('#rank-sync-details, #rank-sync-timeline').count(),0)
                page.select_option('#detail-rank','rank1')
                page.locator('.trace-role-guide[data-side=npu][data-model-role=draft][data-step-id="rank1:execute:001"]').press('Enter')
                self.assertEqual(page.locator('#detail-rank').input_value(),'rank1')
                self.assertEqual(page.locator('#detail-step').input_value(),'rank1:execute:001')
                self.assertEqual(page.locator('#detail-scope').input_value(),'draft')
                page.select_option('#detail-step','overview');page.select_option('#rank-detail-step','rank1:execute:002')
                self.assertEqual(page.locator('.trace-role-guide').count(),6)
                self.assertEqual(errors,[])
            finally:browser.close()


if __name__=='__main__':unittest.main()
