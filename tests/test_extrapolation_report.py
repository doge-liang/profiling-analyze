"""Contract and CLI regression tests using explicitly synthetic arithmetic."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import zipfile

from profiling_analyze.extrapolation_report import comparison_summary,extrapolation_presentation,normalize_cases,render_report,run_cases,semantic_snapshot,source_scope_snapshot
from profiling_analyze.report_export import export_reports
from tests.support import scratch_directory


def sample_report():
    source_model=dict(num_hidden_layers=8,num_experts_per_tok=16,n_routed_experts=224,
        hidden_size=7168,moe_intermediate_size=4096,compress_ratios=[128,128,4,128,4,128,4,128,0,0,0])
    main_ratios=source_model['compress_ratios'][:8]+[4 if i%2==0 else 128 for i in range(8,61)]
    target=dict(main=dict(source_model,num_hidden_layers=61,num_experts_per_tok=24,n_routed_experts=1792,compress_ratios=main_ratios),
        draft=dict(source_model,num_hidden_layers=3,num_experts_per_tok=24,n_routed_experts=1792,compress_ratios=[0,0,0]))
    config=dict(bs=4,draft_tokens=7,effective_tokens_per_round=5.2,base_ep=16,target_ep=128,
        source_dp=16,target_dp=64,source_devices=16,target_devices=64,target_chips_per_card=2,
        draft_layers=3,ranks_per_node=8,traffic_scope='interhost',trim_rounds=0)
    classes=[dict(role=role,attention=attention,wall_ms=wall,dispatch_ms=d,combine_ms=c,routed_compute_ms=g,
        reference_layers=refs,samples=12,target_layers=layers) for role,attention,wall,d,c,g,refs,layers in
        [('main','HCA',1.,.1,.15,.2,[1,3,5,7],31),('main','CSA',2.,.2,.25,.3,[2,4,6],30),('draft','SWA',3.,.3,.35,.4,[0,1,2],3)]]
    roles=[dict(role='main',source_layer_envelopes_ms=15.,source_gap_ms=.7,reference_gap_mean_ms=.1),
        dict(role='draft',source_layer_envelopes_ms=9.,source_gap_ms=.4,reference_gap_mean_ms=.2)]
    partition=dict(source_cycle_ms=29.1,residual_ms=4.,closed=True)
    methods=[]
    for name,factor,extra in [('method1',2.8125,.014),('method2',2.,0.),('method3',1.,0.)]:
        cycle=sum(row['target_layers']*(row['wall_ms']+row['routed_compute_ms']*.5+(row['dispatch_ms']+row['combine_ms'])*(factor-1)+2*extra) for row in classes)+.7+5.3+.4+4
        methods.append(dict(id=name,name=name,status='LAYER_MEAN_ESTIMATE',cycle_ms=cycle,
            tpot_ms=cycle/5.2,per_device_tokens_s=1000*4*64*5.2/(cycle*64),selected_rank='dp0',source_rank='dp0',
            class_means=copy.deepcopy(classes),role_details=copy.deepcopy(roles),source_partition=partition,
            rank_selection=dict(selected_rank='dp0'),reasons=[],breakdown=[],target_stage_breakdowns=[],
            comm_model=dict(extra_ms_per_call=extra)))
    epoch=1770000000000000123
    layers=[dict(role='main' if i<8 else 'draft',layer=i if i<8 else i-8,start_ns=str(epoch+i*10000),end_ns=str(epoch+i*10000+1000)) for i in range(11)]
    case=dict(name='SYNTHETIC_ARITHMETIC',source_model=source_model,target_model=target,config=config,
        captures=[dict(rank='dp0',path='synthetic.csv',sha256='synthetic only')],
        source=dict(aggregate=dict(cycle_ms=29.1)),measurements=[dict(rank='dp0',rounds=[dict(round_id='synthetic-0',duration_ms=29.1,start_ns=str(epoch),end_ns=str(epoch+29100000),layers=layers)])],
        projection=dict(layer_mean_methods=methods))
    return dict(schema_version=2,profile_version='synthetic contract only',cases=[case],failures=[],communication_reference=dict(rows=[]))


class ExtrapolationReportTests(unittest.TestCase):
    def test_nested_pmu_evidence_keeps_ownership_and_json_location(self):
        document=sample_report()
        layer=document['cases'][0]['measurements'][0]['rounds'][0]['layers'][0]
        layer['kernels']=[dict(name='SyntheticMatMul',pmu={'a/b~c':{'value':.25}})]
        layer['operator_breakdown']=dict(rows=[dict(kind='operator',label='SyntheticCollective',members=[dict(row_index=2)])])
        _,content=semantic_snapshot(document)
        location='/cases/0/measurements/0/rounds/0/layers/0/kernels/0/pmu/a~1b~0c'
        block=next(block for block in content['blocks'] if block['source_path']==location)
        self.assertEqual(block['topic'],7)
        self.assertEqual(block['context'],dict(role='main',layer=0,round_id='synthetic-0',operator='SyntheticMatMul'))
        self.assertEqual(block['rank'],'dp0')
        member=next(block for block in content['blocks'] if block['source_path'].endswith('/operator_breakdown/rows/0/members'))
        self.assertEqual(member['context']['operator'],'SyntheticCollective')
        self.assertTrue(any(block['topic']==4 for block in content['blocks']))

    def test_current_archive_scope_detects_deleted_source_despite_cached_csv(self):
        with scratch_directory() as folder:
            root=Path(folder);source=root/'source';source.mkdir()
            archive=source/'case.tar.gz';archive.write_bytes(b'synthetic archive identity')
            cache=root/'kernel_details.csv';cache.write_text('synthetic cached data',encoding='utf-8')
            config=dict(cases=[dict(name='case',profiling_archive=str(archive),inputs=[dict(path=str(cache))])],
                source_scope=dict(root=str(source),selection='all_archives',pattern='*.tar.gz',
                    archives=[dict(case='case',path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())]))
            snapshot=source_scope_snapshot(config,root)
            self.assertEqual(snapshot['archives'][0]['case'],'case')
            archive.unlink()
            self.assertTrue(cache.is_file())
            with self.assertRaisesRegex(ValueError,'inventory changed'):source_scope_snapshot(config,root)

    def test_current_archive_scope_detects_added_and_changed_archives(self):
        with scratch_directory() as folder:
            root=Path(folder);archive=root/'case.tar.gz';archive.write_bytes(b'synthetic one')
            config=dict(cases=[dict(name='case',profiling_archive=str(archive))],source_scope=dict(root=str(root),selection='all_archives',
                archives=[dict(case='case',path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())]))
            extra=root/'extra.tar.gz';extra.write_bytes(b'new source')
            with self.assertRaisesRegex(ValueError,'inventory changed'):source_scope_snapshot(config,root)
            extra.unlink();archive.write_bytes(b'changed source')
            with self.assertRaisesRegex(ValueError,'changed'):source_scope_snapshot(config,root)

    def test_single_and_batch_extrapolation_names_keep_source_and_steps(self):
        document=sample_report()
        stem='10t_e224_dp16_ep16_bs4_s7_api1_decode_1101'
        document['cases'][0]['config']['source_conditions']={'case':{'name':stem}}
        named=extrapolation_presentation(document)
        self.assertEqual(named['filename'],stem+'_ext.html')
        extra=copy.deepcopy(document['cases'][0])
        extra['config']['draft_tokens']=9
        extra['config']['bs']=8
        document['cases'].append(extra)
        named=extrapolation_presentation(document)
        self.assertIn('_s7-9_',named['filename'])
        self.assertEqual(named['zip_filename'],Path(named['filename']).with_suffix('.zip').name)
        for case in document['cases']:case['config']['api_server_count']=2
        self.assertIn('_api2_',extrapolation_presentation(document)['filename'])
        for case in document['cases']:case['config']['acceptance']=.55
        self.assertIn('_accrate0.55_',extrapolation_presentation(document)['filename'])

    def test_normalization_preserves_physical_cards_and_source_partition(self):
        report=sample_report()
        cases,unavailable=normalize_cases(report)
        self.assertFalse(unavailable)
        self.assertEqual(cases[0]['params']['target_chips'],2)
        self.assertEqual(cases[0]['params']['target_devices'],64)
        self.assertEqual(cases[0]['params']['target_dp'],64)
        self.assertEqual(cases[0]['methods'][0]['source_cycle'],29.1)
        self.assertEqual(cases[0]['params']['hca'],31)
        self.assertEqual(cases[0]['neff'],5.2)

    def test_comparison_groups_follow_source_conditions(self):
        report=sample_report()
        second=copy.deepcopy(report['cases'][0]);second['name']='SYNTHETIC_BS8';second['config']['bs']=8
        report['cases'].append(second)
        summaries=comparison_summary(report)['cases']
        self.assertIn('mean_main_chain_ms',summaries[0])
        self.assertNotIn('mean_target_forward_ms',summaries[0])
        self.assertEqual(summaries[0]['comparison_group'],summaries[1]['comparison_group'])
        second['config']['source_dp']=8
        summaries=comparison_summary(report)['cases']
        self.assertNotEqual(summaries[0]['comparison_group'],summaries[1]['comparison_group'])
        second['config']['source_dp']=16
        duplicate=copy.deepcopy(report['cases'][0]);duplicate['name']='SYNTHETIC_REPEAT'
        report['cases'].append(duplicate)
        self.assertEqual(comparison_summary(report)['cases'][0]['comparison_group'],comparison_summary(report)['cases'][2]['comparison_group'])

    def test_unavailable_projection_keeps_source_evidence(self):
        document=sample_report()
        for method in document['cases'][0]['projection']['layer_mean_methods']:
            method['status']='UNAVAILABLE'
            method['cycle_ms']=None
            method['class_means']=[]
            method['role_details']=[]
            method['source_partition']={}
        cases,unavailable=normalize_cases(document)
        self.assertFalse(cases)
        self.assertEqual(len(unavailable),1)
        workbook,content=semantic_snapshot(document)
        self.assertTrue(any(block['topic']==4 for block in content['blocks']))
        self.assertGreater(workbook['coverage']['record_cells'],0)

    def test_cli_redraw_is_offline_self_contained_and_read_only(self):
        with scratch_directory() as folder:
            root=Path(folder)
            source=root/'model_architecture_report.json'
            source.write_text(json.dumps(sample_report()),encoding='utf-8')
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            result=subprocess.run([sys.executable,'-m','profiling_analyze','ep-report','--input',str(source),'--output',str(root/'result')],capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stderr)
            page=(root/'result/workload_report.html').read_text(encoding='utf-8')
            self.assertIn('data:font/woff2;base64,',page)
            self.assertIn('initializeReportIndex()',page)
            self.assertIn('方法一 · 跨节点份额外推',page)
            self.assertIn('Dispatch / Combine 每次附加耗时',page)
            self.assertIn('id="analysisSource"',page)
            self.assertNotIn('id="excelCharts"',page)
            self.assertNotIn('逐轮实测波动',page)
            self.assertNotIn('源完整周期的逐轮变化',page)
            for prefix in ('sTrend','bsTrend'):
                self.assertIn('id="'+prefix+'Panel"',page)
                for metric in ('full','tpot','throughput','gmm','dispatch','combine'):
                    self.assertIn('id="'+prefix+'-'+metric+'"',page)
            self.assertNotIn('id="estimateMetric"',page)
            self.assertNotIn('id="estimateMetricBs"',page)
            self.assertNotIn('id="kPct"',page)
            self.assertNotIn('id="kEight"',page)
            self.assertNotIn('percent:(full/m.source_cycle-1)',page)
            self.assertIn('平均每层增加 %',page)
            self.assertIn('id="durationRows"',page)
            self.assertIn('id="sTrend-fullLegend"',page)
            self.assertIn('id="trendKindS"',page)
            self.assertIn('id="operatorViewHelp"',page)
            self.assertIn('data-value="operator-share"',page)
            self.assertNotIn('data-series="operator-share"',page)
            self.assertNotIn('class="share-axis"',page)
            self.assertIn('先累计每个参考层中该算子的多次调用耗时，再对参考层和保留周期求平均',page)
            self.assertIn('data-y-title',page)
            self.assertIn('纵轴 · ',page)
            self.assertIn('data-x-title',page)
            self.assertNotIn('>横轴 · ',page)
            self.assertIn('class="chart-axes"',page)
            inputs=json.loads((root/'result/extrapolation_inputs.json').read_text(encoding='utf-8'))
            self.assertEqual(inputs['source']['cycles'],1)
            self.assertEqual(inputs['source']['parser_version'],'synthetic contract only')
            self.assertNotIn('id="sheetTable"',page)
            self.assertNotIn('url(fonts/',page)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),before)
            render_report(source,root/'reproduced')
            self.assertEqual((root/'result/workload_report.html').read_bytes(),(root/'reproduced/workload_report.html').read_bytes())
            export=export_reports([root/'result/workload_report.html'],root/'synthetic_profiling_report.zip')
            with zipfile.ZipFile(root/'synthetic_profiling_report.zip') as archive:
                self.assertIsNone(archive.testzip())
            self.assertTrue(export)

    def test_bad_schema_and_existing_destination_fail(self):
        with scratch_directory() as folder:
            root=Path(folder)
            source=root/'input.json'
            source.write_text('{"schema_version":1,"cases":[]}',encoding='utf-8')
            with self.assertRaises(ValueError):render_report(source,root/'bad')
            self.assertFalse((root/'bad/workload_report.html').exists())
            source.write_text(json.dumps(sample_report()),encoding='utf-8')
            render_report(source,root/'result')
            with self.assertRaises(ValueError):render_report(source,root/'result')

    def test_declared_csv_evidence_and_missing_attachments_are_visible(self):
        with scratch_directory() as folder:
            root=Path(folder)
            document=sample_report()
            document['detail_tables']={'round_estimates':'round_estimates.csv','compute_evidence':'missing.csv'}
            source=root/'input.json';source.write_text(json.dumps(document),encoding='utf-8')
            evidence=root/'round_estimates.csv';evidence.write_text('case,method,rank,round_id,cycle_ms\nSYNTHETIC_ARITHMETIC,method1,dp0,synthetic-0,12.5\n',encoding='utf-8')
            before=evidence.read_bytes()
            result=render_report(source,root/'result')
            self.assertEqual(result['attachments'][0]['status'],'AVAILABLE')
            self.assertEqual(result['attachments'][0]['record_count'],1)
            self.assertEqual(result['attachments'][1]['status'],'UNAVAILABLE')
            self.assertEqual(evidence.read_bytes(),before)

    def test_engine_runner_records_external_producer_and_fails_cleanly(self):
        with scratch_directory() as folder:
            root=Path(folder)
            engine=root/'engine';engine.mkdir()
            fixture=root/'native.json';fixture.write_text(json.dumps(sample_report()),encoding='utf-8')
            stub="import json,sys,shutil\nfrom pathlib import Path\nconfig=Path(sys.argv[1]);out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True)\nsource=json.loads(config.read_text())['fixture'];shutil.copyfile(source,out/'model_architecture_report.json')\nprint('synthetic producer contract')\n"
            (engine/'profile_ep128.py').write_text(stub,encoding='utf-8')
            cases=root/'cases.json';cases.write_text(json.dumps(dict(schema_version=2,cases=[],fixture=str(fixture))),encoding='utf-8')
            result=run_cases(cases,engine,root/'result')
            self.assertTrue(Path(result['output']).is_file())
            provenance=json.loads((root/'result/analysis_provenance.json').read_text(encoding='utf-8'))
            self.assertEqual(provenance['exit_code'],0)
            self.assertEqual(set(provenance['engine_files']),{'profile_ep128.py'})
            self.assertEqual(provenance['engine_files']['profile_ep128.py'],hashlib.sha256((engine/'profile_ep128.py').read_bytes()).hexdigest())
            partial=sample_report()
            partial['failures']=[dict(case='SYNTHETIC_UNSUPPORTED',error='synthetic missing boundary')]
            fixture.write_text(json.dumps(partial),encoding='utf-8')
            (engine/'profile_ep128.py').write_text(stub+'raise SystemExit(1)\n',encoding='utf-8')
            result=run_cases(cases,engine,root/'partial')
            self.assertEqual(result['status'],'PARTIAL')
            self.assertEqual(result['parser_exit_code'],1)
            self.assertEqual(result['validation']['native_failures'],partial['failures'])
            (engine/'profile_ep128.py').write_text('raise SystemExit(7)\n',encoding='utf-8')
            with self.assertRaises(ValueError):run_cases(cases,engine,root/'failed')
            self.assertFalse((root/'failed/report/workload_report.html').exists())
            self.assertEqual(json.loads((root/'failed/analysis_provenance.json').read_text(encoding='utf-8'))['exit_code'],7)


if __name__=='__main__':
    unittest.main()
