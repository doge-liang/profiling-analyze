import copy
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from profiling_analyze.__main__ import main
from profiling_analyze.report_structure import host_dispatch, phase_catalog
from profiling_analyze.test_conditions import load_test_conditions, attach_test_conditions
from profiling_analyze.workload_html import _prepare, render_report
from tests.support import scratch_directory
from tests import test_cli, test_workload_data, test_workload_html
from tests.test_workload_data import fixture
from tests.test_workload_html import fixture as html_fixture


def layer_fixture(variants=False):
    events, model, kernels, add = fixture((0, 100))
    model['runtime_evidence'] = dict(source_authority='user_confirmed_runtime_tree',
        sources={key: dict(status='reviewed_source_match') for key in ('layer', 'dspark')},
        derived_config=dict(main_layer_count=2, dspark_layer_count=1))
    for step, base in enumerate((0,100)):
        for start in (base+10,base+50):
            for name,left,duration in [('HcPre',0,1),('KvQuantSparseAttnSharedkv',2,3),('HcPost',8,1),
                                       ('HcPre',12,1),('MoeDistributeDispatchV3',14,2),
                                       ('MoeDistributeCombineV3',17,2),('HcPost',20,1)]:
                add(name,start+left,duration,step=step)
                kernels[-1]['aic_mac_ratio']='0.5'
                if variants and name=='HcPre' and left==12:
                    kernels[-1]['Input Shapes']='8192,4;4,8'
                    kernels[-1]['Output Shapes']='8192,8'
    return test_workload_data.WorkloadDataTests().build(events,model,kernels)


class ReportStructureTests(unittest.TestCase):
    def test_multi_rank_conditions_propagate_without_reference_details(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root=Path(folder);ranks=[]
            for rank in ('0','1'):
                parent=root/rank;parent.mkdir()
                profile,_=test_cli.PipelineTests().make_profile(parent)
                path=profile/'trace_view.json'
                trace=json.loads(path.read_text(encoding='utf-8'))
                trace['traceEvents'][0]['pid']+=int(rank)
                path.write_text(json.dumps(trace),encoding='utf-8')
                ranks.append(dict(rank_id=rank,profile=str(profile)))
            (root/'model.json').write_text('{"num_hidden_layers":8}',encoding='utf-8')
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=1,run_id='test',ranks=ranks,
                                                 model_config='model.json',reference_details=False)),encoding='utf-8')
            out=root/'out'
            self.assertEqual(main(['multi-rank','--manifest',str(manifest),'--output',str(out)]),0)
            data=json.loads((out/'report_data.json').read_text(encoding='utf-8'))
            self.assertEqual(data['test_conditions']['models']['target']['num_hidden_layers'],8)
            self.assertTrue((out/'test_conditions.json').is_file())
            self.assertEqual({r['rank_id'] for r in data['rank_timing_reports']},{'0','1'})
            self.assertTrue(all(r['drilldown']['steps'] for r in data['rank_timing_reports']))

    def test_dummy_model_context_independent_of_runtime_and_measurements(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(folder)
            profile, _ = test_cli.PipelineTests().make_profile(root)
            config = root/'config.json'
            config.write_text(json.dumps(dict(num_hidden_layers=8, hidden_size=4096, compress_ratios=[4]*128)), encoding='utf-8')
            conditions = root/'conditions.json'
            conditions.write_text(json.dumps(dict(schema_version=1, case=dict(load_mode='dummy'), models=dict(target={}),
                                                   speculation=dict(enabled=False))), encoding='utf-8')
            reports = []
            for name, extra in [('plain', []), ('configured', ['--test-conditions', str(conditions), '--model-config', str(config)])]:
                out = root/name
                self.assertEqual(main(['report', '--profile', str(profile), '--output', str(out), *extra]), 0)
                reports.append(json.loads((out/'report_data.json').read_text(encoding='utf-8')))
            before, after = reports
            self.assertEqual(before['views'], after['views'])
            self.assertEqual(before['steps'], after['steps'])
            self.assertEqual(before['drilldown'], after['drilldown'])
            self.assertEqual(after['test_conditions']['case']['load_mode'], 'dummy')
            self.assertFalse(after['test_conditions']['sources']['model_config']['measured'])
            self.assertEqual(len(_prepare(after)['test_conditions']['models']['target']['compress_ratios']), 128)
            self.assertTrue((root/'configured'/'test_conditions.json').is_file())

    def test_invalid_context_and_conflicts(self):
        with scratch_directory() as folder:
            path=Path(folder)/'conditions.json'
            for text in ['[]', '{"schema_version":true}', '{"schema_version":1,"case":[]}',
                         '{"schema_version":1,"deployment":{"dp":0}}',
                         '{"schema_version":1,"speculation":{"enabled":"false"}}',
                         '{"schema_version":1,"schema_version":1}',
                         '{"schema_version":1,"models":{"target":{"hidden_size":NaN}}}']:
                path.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError): load_test_conditions(path)
        data=dict(model_config=dict(num_hidden_layers=8))
        attach_test_conditions(data, dict(models=dict(target=dict(num_hidden_layers=12))))
        self.assertEqual(data['model_config']['num_hidden_layers'], 8)
        self.assertEqual(data['test_conditions']['conflicts'][0]['supplied'], 12)

    def test_overlap_is_intersection_and_free_not_model_gap(self):
        events, model, kernels, add=fixture()
        add('MAT',100,20,step=1)
        add('hcom_allReduce',110,20,step=1,stream=6,task_type='HCCL')
        data=test_workload_data.WorkloadDataTests().build(events,model,kernels)
        detail=next(s for s in data['drilldown']['steps'] if s['step_id'].endswith('001') and s['scope']=='model')
        self.assertEqual(detail['duration_ns'],30000)
        self.assertEqual(detail['metrics']['compute_union_ns']['value'],20000)
        self.assertEqual(detail['metrics']['communication_union_ns']['value'],20000)
        self.assertEqual(detail['metrics']['communication_overlap_ns']['value'],10000)
        self.assertIsNone(detail['metrics']['free_ns']['value'])
        self.assertIsNone(detail['metrics']['memory_ns']['value'])
        self.assertEqual(len(phase_catalog()),10)
        self.assertTrue(all(s['duration_ns'] is None for s in phase_catalog()))

    def test_layer_calls_retain_real_windows_and_resource_samples(self):
        data=layer_fixture()
        calls=data['drilldown']['calls']
        self.assertEqual(len(calls),4)
        self.assertTrue(all(c['duration_ns']==21000 for c in calls))
        self.assertTrue(all(c['operators'] and c['lanes'] for c in calls))
        self.assertTrue(all(c['metrics']['free_ns']['value'] is None for c in calls))
        self.assertTrue(all(op['resource_ratios']['cube']['value']==50 for c in calls for op in c['operators']))
        from profiling_analyze.workload_data import refresh_resource_ratios
        for kernel in data['kernels']: kernel['raw']['aic_mac_ratio']='0.25'
        refresh_resource_ratios(data)
        self.assertTrue(all(op['resource_ratios']['cube']['value']==25 for c in calls for op in c['operators']))

    def test_dispatch_deduplicates_graph_submission_and_rejects_conflicts(self):
        events=[dict(ph='X',name='AscendCL@aclmdlExecuteAsync',ts=10,dur=5,pid=1,tid=7),
                dict(ph='X',name='AscendCL@aclrtSynchronizeStream',ts=20,dur=30,pid=1,tid=7)]
        model=dict(rank_id='r', events=[dict(source_index=5,cpu_step_ids=['s'],association_confidence='inferred'),
                                        dict(source_index=6,cpu_step_ids=['s'],association_confidence='inferred')],
                   association_chains=[dict(kind='runtime_connection',source_indices=[2,0,i],cpu_step_ids=['s']) for i in (5,6)])
        model['association_chains'].append(dict(kind='runtime_connection',source_indices=[2,1,5],cpu_step_ids=['s']))
        samples=host_dispatch(events,model)
        self.assertEqual(samples[0]['duration_ns'],5000)
        self.assertEqual(len(samples[0]['intervals']),1)
        model['events'][1]['cpu_step_ids']=['other']
        model['association_chains'][1]['cpu_step_ids']=['other']
        self.assertEqual(host_dispatch(events,model),[])
        for row in model['events']: row['association_confidence']='conflict'
        self.assertEqual(host_dispatch(events,model),[])

    def test_all_rank_samples_survive_embedding_and_old_reports_have_boundaries(self):
        data=html_fixture()
        data['drilldown']=dict(rank_id='r',steps=[],calls=[],phase_samples=[dict(step_id=str(i)) for i in range(120)])
        self.assertEqual(len(_prepare(data)['drilldown']['phase_samples']),120)
        del data['drilldown']
        self.assertEqual(len(_prepare(data)['drilldown']['steps']),6)


class StructureBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_workload_html.WorkloadHtmlBrowserTests.setUpClass()
        cls.executable=test_workload_html.WorkloadHtmlBrowserTests.executable
        cls.playwright_factory=staticmethod(test_workload_html.WorkloadHtmlBrowserTests.playwright_factory)

    def test_unified_operator_scope_resources_and_cross_rank_filters(self):
        data=layer_fixture(variants=True)
        data['assets']=dict(signatures_csv='report_signatures.csv')
        sid=data['steps'][1]['step_id']
        view=next(v for v in data['views'] if v['selection']==sid and v['scope']=='model')
        outside=copy.deepcopy(view['operators'][0]);outside['name']='OutsideLayer'
        outside['signatures'][0]['source_event_ids']=['outside-source-event']
        view['operators'].append(outside)
        view['auxiliary']=[dict(name='AuxiliaryTask',category='outside_model',count=1,duration_ns=1000)]
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder);browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('#layer-statistics table')
                overview=page.locator('#overview-statistics').inner_html()
                page.select_option('#layer-role','model');page.select_option('#layer-id','all')
                self.assertIn('OutsideLayer',page.locator('#layer-operator-heatmap').inner_text())
                self.assertIn('AuxiliaryTask',page.locator('#operator-auxiliary').text_content())
                self.assertTrue(page.locator('#layer-flow').is_hidden())
                self.assertTrue(page.locator('#layer-operator-contribution').is_hidden())
                page.locator('#layer-operator-heatmap button').filter(has_text='OutsideLayer').click()
                page.locator('#operator-detail summary').click()
                page.wait_for_selector('#operator-detail pre')
                self.assertIn('outside-source-event',page.locator('#operator-detail pre').text_content())
                selected=page.locator('#operator-detail').get_attribute('data-selected-operator')
                page.select_option('#layer-resource-view','bars')
                self.assertTrue(page.locator('#layer-operator-heatmap').is_hidden())
                self.assertTrue(page.locator('#layer-operator-contribution').is_visible())
                self.assertEqual(page.locator('#operator-detail').get_attribute('data-selected-operator'),selected)
                self.assertEqual(page.locator('.operator-signature-detail').count(),1)
                self.assertGreater(page.locator('#operator-evidence-links a').count(),0)
                self.assertEqual(page.locator('#overview-statistics').inner_html(),overview)
                cross=page.locator('#pareto-table').inner_html()
                page.select_option('#overview-step-select',data['steps'][0]['step_id'])
                self.assertEqual(page.locator('#pareto-table').inner_html(),cross)
                page.select_option('#operator-scope','draft')
                self.assertEqual(page.locator('#layer-role').input_value(),'model')
                page.select_option('#operator-step',sid)
                self.assertIn('1 个',page.locator('#pareto-context').inner_text())
                page.reload();page.wait_for_selector('#layer-statistics table')
                self.assertEqual(page.locator('#operator-scope').input_value(),'draft')
                self.assertEqual(page.locator('#operator-step').input_value(),sid)
                self.assertEqual(page.locator('#layer-id').input_value(),'all')
                self.assertEqual(page.locator('#layer-resource-view').input_value(),'bars')
                page.select_option('#layer-id','main:0')
                self.assertNotIn('OutsideLayer',page.locator('#layer-operator-heatmap').text_content())
                self.assertEqual(errors,[])
            finally:browser.close()

    def test_rank_summary_step_selection_five_metrics_and_timeline_share_scope(self):
        from tests.test_phase_trace import range_fixture
        data=range_fixture()
        for report in data['rank_timing_reports']:
            for item in report['drilldown'].get('steps',[]):
                item['metrics']={key:dict(value=item['duration_ns']*ratio,unit='ns') for key,ratio in [
                    ('compute_union_ns',.4),('communication_union_ns',.3),('communication_overlap_ns',.1),('free_ns',.2)]}
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder);browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('#rank-step-summary table')
                self.assertEqual(page.locator('#rank-analysis > h3').all_text_contents(),['数据表','所选 Step 耗时与占比','时间线'])
                self.assertFalse(page.locator('#rank-supporting-details').evaluate('(e)=>e.open'))
                self.assertTrue(page.locator('#model-entry-inputs').is_hidden())
                self.assertTrue(page.locator('#phase-evidence').is_hidden())
                self.assertTrue(page.locator('#raw-step-latencies').evaluate('(e)=>e.closest("#rank-supporting-details")!==null'))
                summary=page.locator('#rank-step-summary').inner_html()
                self.assertEqual(page.locator('#rank-step-summary tbody td').all_text_contents(),['3 / 3','6 ms','18 ms','8 ms','4 ms'])
                labels=page.locator('#rank-step-breakdown tbody tr td:first-child').all_text_contents()
                self.assertEqual(labels,['计算时间','通信时间','访存时间','通信计算掩盖时间','Free'])
                rows=page.locator('#rank-step-breakdown tbody tr')
                self.assertEqual(rows.nth(0).locator('td').all_text_contents(),['计算时间','1.6 ms','40%'])
                self.assertEqual(rows.nth(2).locator('td').all_text_contents(),['访存时间','未测量',''])
                self.assertEqual(rows.nth(3).locator('td').all_text_contents(),['通信计算掩盖时间','0.4 ms','10%'])
                self.assertEqual(rows.nth(4).locator('td').all_text_contents(),['Free','0.8 ms','20%'])
                page.select_option('#rank-detail-step','rank0:execute:002')
                self.assertEqual(page.locator('#detail-step').input_value(),'overview')
                self.assertEqual(page.locator('#rank-step-summary').inner_html(),summary)
                self.assertEqual(rows.nth(0).locator('td').all_text_contents(),['计算时间','2.4 ms','40%'])
                self.assertIn('rank0:execute:002',page.locator('#rank-step-timeline svg').get_attribute('aria-label'))
                self.assertEqual(page.locator('#rank-step-table button[aria-pressed=true]').text_content(),'rank0:execute:002')
                page.locator('#rank-step-table button[data-step-id="rank0:execute:003"]').press('Enter')
                self.assertEqual(page.locator('#rank-detail-step').input_value(),'rank0:execute:003')
                self.assertEqual(page.locator('#rank-step-summary').inner_html(),summary)
                self.assertIn('rank0:execute:003',page.locator('#rank-step-timeline-context').text_content())
                page.reload();page.wait_for_selector('#rank-step-summary table')
                self.assertEqual(page.locator('#rank-detail-step').input_value(),'rank0:execute:003')
                page.select_option('#detail-rank','rank1')
                self.assertEqual(page.locator('#rank-detail-step').input_value(),'rank1:execute:001')
                page.select_option('#detail-scope','draft')
                self.assertIn('Draft',page.locator('#rank-step-timeline-context').text_content())
                self.assertNotIn('rank0:',page.locator('#rank-step-table').text_content())
                page.select_option('#detail-rank','empty')
                self.assertTrue(page.locator('#rank-detail-step').is_disabled())
                self.assertEqual(page.locator('#rank-step-timeline svg').count(),0)
                self.assertEqual(page.locator('#rank-step-summary tbody td').all_text_contents(),['0 / 0','','','',''])
                self.assertEqual(errors,[])
            finally:browser.close()

    def test_chapter_controls_link_local_views_and_leave_other_chapters_unchanged(self):
        from profiling_analyze.rank_overview import build_rank_overview
        first=layer_fixture(variants=True)
        second=json.loads(json.dumps(first).replace('rank7:', 'rank8:'))
        second['metadata']['rank_id']='rank8';second['metadata']['trace_digest']='second-trace'
        second['drilldown']['rank_id']='rank8'
        reports={'0':first,'1':second}
        mapping=dict(evidence='fixture explicit mapping',groups=[dict(step_id=s['step_id'],rank_steps={'0':s['step_id'],'1':s['step_id'].replace('rank7:','rank8:')}) for s in first['steps']])
        data=copy.deepcopy(first);data['rank_overview']=build_rank_overview(reports,mapping,'0')
        data['rank_timing_reports']=[dict(rank_id=rank,steps=r['steps'],views=r['views'],drilldown=r['drilldown']) for rank,r in reports.items()]
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('#layer-statistics table')
                self.assertEqual(page.locator('#chapter-toolbar select').count(),0)
                self.assertEqual(page.locator('#chapter-toolbar nav a').count(),4)
                self.assertEqual(page.locator('#test-conditions select').count(),0)
                self.assertEqual(page.locator('#pipeline-step, #scope-select, #raw-rank-select').count(),0)
                self.assertEqual(page.get_by_text('沿用上一节选择',exact=True).count(),0)
                self.assertEqual(page.locator('#overview .section-filter').count(),1)
                overview=page.locator('#overview-statistics').inner_html()
                layer=page.locator('#layer-statistics').inner_html()
                page.select_option('#detail-rank','1');page.select_option('#detail-step','all');page.select_option('#detail-scope','main')
                self.assertIn('rank8:',page.locator('#rank-step-table').text_content())
                self.assertEqual(page.locator('#step-latency-chart [data-step]').count(),2)
                page.locator('#rank-supporting-details > summary').click()
                page.locator('#raw-step-latencies > summary').click()
                page.locator('#step-latency-chart [data-step]').last.click()
                self.assertIn('rank8:execute:001',page.locator('#rank-step-breakdown').text_content())
                self.assertEqual(page.locator('#overview-statistics').inner_html(),overview)
                self.assertEqual(page.locator('#layer-statistics').inner_html(),layer)
                detail=page.locator('#rank-step-table').inner_html()
                page.select_option('#layer-rank','1');page.select_option('#layer-step','all');page.select_option('#layer-role','model')
                self.assertEqual(page.locator('#layer-statistics tbody tr').count(),3)
                self.assertEqual(page.locator('#layer-call option').count(),2)
                self.assertIn('rank8:',page.locator('#layer-flow').text_content())
                self.assertEqual(page.locator('#rank-step-table').inner_html(),detail)
                self.assertEqual(page.locator('#overview-statistics').inner_html(),overview)
                page.select_option('#overview-step-select','rank7:execute:000')
                self.assertEqual(page.locator('#detail-rank').input_value(),'1')
                self.assertEqual(page.locator('#detail-step').input_value(),'all')
                self.assertEqual(page.locator('#detail-scope').input_value(),'main')
                self.assertIn('rank8:execute:001',page.locator('#rank-step-breakdown').text_content())
                self.assertEqual(page.locator('#layer-step').input_value(),'all')
                self.assertEqual(page.locator('#layer-role').input_value(),'model')
                page.select_option('#layer-rank','0');page.select_option('#layer-step','rank7:execute:001')
                page.reload();page.wait_for_selector('#layer-statistics table')
                for selector,expected in [('#overview-step-select','rank7:execute:000'),('#detail-rank','1'),('#detail-step','all'),('#detail-scope','main'),('#layer-rank','0'),('#layer-step','rank7:execute:001'),('#layer-role','model')]:
                    self.assertEqual(page.locator(selector).input_value(),expected)
                self.assertEqual(errors,[])
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()

    def test_dp_sync_counts_and_nested_times_use_separate_host_axis(self):
        from tests.test_dp_sync import sync_fixture
        from profiling_analyze.dp_sync import build_dp_sync, attach_dp_sync
        events,model,_,_=sync_fixture()
        evidence=build_dp_sync(events,model)
        data=layer_fixture()
        for row in evidence['anchors']+evidence['step_pairs']:row['step_id']='rank7:execute:001'
        attach_dp_sync(data['drilldown'],evidence)
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('#dp-sync-statistics table',state='attached')
                page.locator('#rank-phase-trace > summary').click();page.locator('#dp-sync-method > summary').click()
                self.assertIn('Target 1 次，Draft 1 次',page.locator('#dp-sync-counts').inner_text())
                self.assertIn('0.02 ms',page.locator('#dp-sync-statistics').inner_text())
                self.assertIn('0.02 ms',page.locator('#dp-sync-statistics').inner_text())
                self.assertIn('0.02 ms',page.locator('#dp-sync-statistics').inner_text())
                self.assertEqual(page.locator('#dp-sync-timeline svg rect').count(),2)
                self.assertEqual(page.locator('#rank-sync-details, #rank-sync-timeline').count(),0)
                page.select_option('#detail-step','rank7:execute:000')
                self.assertEqual(page.locator('#dp-sync-timeline svg').count(),0)
                self.assertNotIn('0 ms',page.locator('#dp-sync-statistics').inner_text())
                self.assertEqual(page.locator('nav a').count(),4)
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()

    def test_four_chapters_preserve_folded_details_and_links(self):
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(layer_fixture(),folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('#layer-statistics table')
                ids=['test-conditions','overview','rank-analysis','layer-analysis']
                self.assertEqual(page.locator('main > section').evaluate_all('(nodes)=>nodes.map(n=>n.id)'),ids)
                self.assertEqual(page.locator('main section').count(),4)
                self.assertEqual(page.locator('main h2').count(),4)
                self.assertEqual(page.locator('nav a').count(),4)
                for parent,child in [('test-conditions','specifications'),('test-conditions','configurations'),
                                     ('overview','resources'),('overview','methods'),('overview','validation'),
                                     ('rank-analysis','tracing'),('layer-analysis','pareto')]:
                    self.assertEqual(page.locator('#'+parent+' #'+child).count(),1)
                page.evaluate("location.hash='signatures'")
                page.wait_for_selector('#layer-analysis',state='visible')
                self.assertEqual(page.locator('#overall-operator-details, #heatmap, #contributions, #signatures').count(),0)
                page.select_option('#overview-step-select','rank7:execute:000')
                self.assertEqual(page.locator('#overview-step-select').input_value(),'rank7:execute:000')
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()

    def test_operator_clicks_resolve_exact_signature_and_layer_column_width(self):
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(layer_fixture(variants=True),folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page(viewport=dict(width=1500,height=1000));page.goto(path.as_uri());page.wait_for_selector('#layer-statistics table')
                self.assertGreaterEqual(page.locator('#layer-statistics th').first.bounding_box()['width'],239)
                self.assertEqual(page.locator('#layer-statistics .layer-name').first.inner_text(),'Target 第 1 层\nlayer_id = 0')
                for chart in ['layer-operator-duration','layer-operator-heatmap','layer-operator-contribution']:
                    page.select_option('#layer-resource-view','bars' if chart=='layer-operator-contribution' else 'table')
                    buttons=page.locator('#'+chart+' [data-layer-operator]').filter(has_text='HcPre')
                    self.assertEqual(buttons.count(),2)
                    self.assertEqual(buttons.all_text_contents(),['HcPre','HcPre'])
                    for index in range(2):
                        button=buttons.nth(index)
                        key=json.loads(button.get_attribute('data-layer-operator'))
                        button.click()
                        detail=page.locator('#operator-detail')
                        self.assertTrue(detail.is_visible())
                        values=detail.locator('tbody tr').all_text_contents()
                        self.assertIn('输入 Shape'+key[1],values)
                        self.assertIn('输出 Shape'+key[4],values)
                        self.assertIn('输入 Dtype'+key[2],values)
                        self.assertIn('输入 Format'+key[3],values)
                        self.assertIn('输出 Dtype'+key[5],values)
                        self.assertIn('输出 Format'+key[6],values)
                        self.assertEqual(button.get_attribute('aria-pressed'),'true')
                    buttons.first.focus();page.keyboard.press('Enter')
                    self.assertEqual(buttons.first.get_attribute('aria-pressed'),'true')
                page.select_option('#layer-resource','vector')
                self.assertTrue(page.locator('#operator-detail').is_visible())
                page.select_option('#layer-id','main:1')
                self.assertTrue(page.locator('#operator-detail').is_hidden())
                page.set_viewport_size(dict(width=650,height=900))
                self.assertGreaterEqual(page.locator('#layer-statistics th').first.bounding_box()['width'],239)
                self.assertTrue(page.locator('#layer-statistics .table-wrap').evaluate('(e)=>e.scrollWidth>e.clientWidth'))
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()

    def test_layer_selection_updates_all_three_operator_views(self):
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(layer_fixture(),folder)
            browser=p.chromium.launch(headless=True,executable_path=self.executable)
            try:
                page=browser.new_page();page.goto(path.as_uri());page.wait_for_selector('#layer-statistics table')
                self.assertEqual(page.locator('#layer-statistics tbody tr').count(),2)
                self.assertIn('0.02 ms',page.locator('#layer-statistics').inner_text())
                self.assertIn('50%',page.locator('#layer-operator-heatmap').inner_text())
                self.assertEqual(page.locator('#layer-flow svg').count(),1)
                self.assertGreater(page.locator('#layer-operator-duration .structure-bar').count(),0)
                page.select_option('#layer-id','main:1')
                self.assertIn('main:1',page.locator('#layer-coverage').inner_text())
                page.select_option('#layer-step','all')
                self.assertEqual(page.locator('#layer-call option').count(),2)
                page.select_option('#layer-role','draft')
                self.assertEqual(page.locator('#layer-operator-duration .structure-bar').count(),0)
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally:browser.close()

    def test_conditions_missing_stages_and_independent_rank_selection(self):
        data=html_fixture()
        attach_test_conditions(data,dict(case=dict(name='Dummy benchmark',load_mode='dummy'),
                                         models=dict(target=dict(num_hidden_layers=8)),speculation=dict(enabled=False)))
        # A second rank with different durations and IDs must not show reference-rank values.
        from profiling_analyze.report_structure import fallback_drilldown
        first=dict(rank_id='0',steps=data['steps'],views=data['views'],drilldown=fallback_drilldown(data))
        second=copy.deepcopy(first);second['rank_id']='1'
        for step in second['steps']: step['step_id']='second:'+step['step_id']
        for step in second['drilldown']['steps']:
            step['step_id']='second:'+step['step_id']
            if step['duration_ns'] is not None: step['duration_ns']*=3
        data['rank_timing_reports']=[first,second]
        data['rank_overview']=dict(reference_rank='0',rank_ids=['0','1'],samples=[],status='available',
            aligned_steps=[dict(step_id=s['step_id'],rank_steps={'0':s['step_id'],'1':'second:'+s['step_id']},excluded_from_overview=i==0) for i,s in enumerate(data['steps'])])
        with scratch_directory() as folder,self.playwright_factory() as p:
            path=render_report(data,folder)
            browser=p.chromium.launch_persistent_context(str(Path(folder)/'browser'),executable_path=self.executable,
                                                         headless=True,args=['--disable-background-networking','--no-first-run'])
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(path.as_uri());page.wait_for_selector('#test-condition-summary table')
                self.assertEqual(page.locator('main section').first.get_attribute('id'),'test-conditions')
                self.assertIn('Dummy',page.locator('#test-case-description').inner_text())
                self.assertEqual(page.locator('#phase-trace-legend [data-stage]').count(),10)
                self.assertEqual(page.locator('#phase-trace-legend .missing').count(),10)
                self.assertEqual(page.locator('#pipeline-phases .trace-event').count(),0)
                self.assertNotIn('0 ms',page.locator('#pipeline-phases').inner_text())
                page.select_option('#detail-rank','1')
                self.assertIn('second:',page.locator('#rank-step-table').inner_text())
                self.assertIn('6 ms',page.locator('#rank-step-summary').inner_text())
                page.select_option('#detail-scope','draft')
                self.assertIn('1.8 ms',page.locator('#rank-step-summary').inner_text())
                page.select_option('#detail-step','all')
                self.assertEqual(page.locator('#rank-step-table tbody tr').count(),2)
                page.locator('#rank-step-table button').first.click()
                self.assertIn('second:rank0:execute:000',page.locator('#rank-step-breakdown').inner_text())
                self.assertEqual(errors,[])
                self.assertNotIn('报告加载失败',page.locator('#schema-notices').inner_text())
            finally: browser.close()
