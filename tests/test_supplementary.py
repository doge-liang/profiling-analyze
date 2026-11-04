import copy
import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from profiling_analyze import supplementary as source
from profiling_analyze.__main__ import main
from profiling_analyze.report_structure import host_dispatch
from profiling_analyze.inventory import inventory
from profiling_analyze.summary import compact_summary, read_report
from profiling_analyze.workload_html import _prepare
from tests.support import scratch_directory
from tests import test_cli
from tests.test_workload_data import fixture


def csv_file(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def supplemental_files(profile):
    csv_file(profile/'operator_details.csv', ['Name','Input Shapes','Host Self Duration(us)','Host Total Duration(us)'], [
        {'Name':'parent','Input Shapes':'','Host Self Duration(us)':'2','Host Total Duration(us)':'8'},
        {'Name':'child','Input Shapes':'2','Host Self Duration(us)':'6','Host Total Duration(us)':'6'},
        {'Name':'child','Input Shapes':'2','Host Self Duration(us)':'4','Host Total Duration(us)':'4'}])
    csv_file(profile/'api_statistic.csv', ['API Name','Level','Time(us)','Count','Avg(us)'], [
        {'API Name':'aclmdlRIExecuteAsync','Level':'acl','Time(us)':'10','Count':'2','Avg(us)':'5'},
        {'API Name':'aclrtSynchronizeEvent','Level':'acl','Time(us)':'90','Count':'3','Avg(us)':'30'},
        {'API Name':'launch','Level':'node','Time(us)':'10','Count':'2','Avg(us)':'5'}])
    csv_file(profile/'step_trace_time.csv', ['Device_id','Step','Free','Computing','Communication','Stage'], [
        {'Device_id':'0','Step':'','Free':'70','Computing':'30','Communication':'0','Stage':'100'}])


def entry_fixture():
    events, model, kernels, add = fixture((0, 100))
    audits = []
    for step, (start, tokens) in enumerate(((10, 32), (110, 16))):
        for j, name in enumerate(('aclnnInplaceCopy_CastAiCore_Cast','aclnnEmbedding_GatherV2AiCore_GatherV2')):
            eid = add(name, start+j*3, 2, step=step, task=7+j)
            raw = kernels[-1]
            raw.update({'Input Shapes':str(tokens) if j==0 else f'100,64;{tokens};1',
                        'Input Data Types':'INT32' if j==0 else 'DT_BF16;INT64;INT64',
                        'Input Formats':'ND' if j==0 else 'ND;ND;ND',
                        'Output Shapes':str(tokens) if j==0 else f'{tokens},64',
                        'Output Data Types':'INT64' if j==0 else 'DT_BF16','Output Formats':'ND'})
            f=model['forwards'][-1];f.update(role_verified=True,step_association_confidence='inferred')
            audits.append(dict(status='matched',source_event_id=eid,owner=f['cpu_step_ids'][0],
                device_forward_ids=[f['device_forward_id']],raw=raw,csv_line=len(audits)+2))
    evidence=dict(status='verified',model_shape=dict(vocab_size=100,hidden_size=64))
    return events,model,audits,evidence


class SupplementaryTests(unittest.TestCase):
    def test_csv_values_keep_export_scope_nulls_and_api_categories(self):
        with scratch_directory() as folder:
            p=Path(folder);supplemental_files(p)
            data=source.read_sources(p)
            child=next(r for r in data['host_operators']['rows'] if r['name']=='child')
            self.assertEqual((child['count'],child['host_self_us'],child['host_total_us']),(2,10,10))
            parent=next(r for r in data['host_operators']['rows'] if r['name']=='parent')
            self.assertEqual((parent['host_self_us'],parent['host_total_us']),(2,8))
            apis=data['apis']['rows']
            self.assertEqual([r['category'] for r in apis],['graph_dispatch','synchronization','other'])
            self.assertEqual(apis[0]['total_us'],10)  # Already cumulative, never multiply by Count.
            self.assertIsNone(apis[0]['min_us'])
            free=data['exporter_free']['rows'][0]
            self.assertEqual(free['metrics_us']['Free'],70)
            self.assertEqual(free['metrics_us']['Communication'],0)
            self.assertIsNone(free['metrics_us']['Preparing'])
            self.assertEqual(free['scope'],'capture_export')
            self.assertIsNone(free['canonical_step_id'])

    def test_invalid_optional_sources_do_not_fabricate_values(self):
        with scratch_directory() as folder:
            p=Path(folder);supplemental_files(p)
            (p/'operator_details.csv').write_text('Name,Host Self Duration(us),Host Total Duration(us)\nx,NaN,1\nx,3,\n',encoding='utf-8')
            data=source.read_sources(p)
            self.assertEqual(data['host_operators']['invalid_row_count'],1)
            self.assertEqual(data['host_operators']['rows'][0]['host_self_us'],3)
            self.assertIsNone(data['host_operators']['rows'][0]['host_total_us'])
            (p/'api_statistic.csv').write_text('Name,Count\nx,2\n',encoding='utf-8')
            self.assertEqual(source.read_sources(p)['apis']['status'],'unsupported_schema')
            (p/'api_statistic.csv').unlink()
            self.assertEqual(source.read_sources(p)['apis']['status'],'not_collected')

    def test_device_mismatch_and_input_mutation_are_rejected(self):
        import sqlite3
        with scratch_directory() as folder:
            root=Path(folder);p=root/'out';p.mkdir();supplemental_files(p)
            (root/'profiler_info_1.json').write_text('{"rank_id":1}',encoding='utf-8')
            with sqlite3.connect(p/'ascend_pytorch_profiler_0.db') as db:
                db.execute('CREATE TABLE RANK_DEVICE_MAP(rankId INTEGER,deviceId INTEGER)')
                db.execute('INSERT INTO RANK_DEVICE_MAP VALUES(0,0)')
            db.close()
            self.assertEqual(source.read_sources(p)['exporter_free']['status'],'invalid')
            bundle={'sources':source.read_sources(p)}
            (p/'api_statistic.csv').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'changed'):source.verify_sources(bundle)

    def test_entry_prefix_preserves_boundary_dtype_and_per_forward_shape(self):
        events,model,kernels,evidence=entry_fixture();before=copy.deepcopy(model)
        rows,issues=source.extract_entry_inputs(model,kernels,evidence)
        self.assertFalse(issues)
        self.assertEqual([r['execution_token_positions'] for r in rows],[32,16])
        self.assertTrue(all(r['dtype']=='INT32' and r['consumer_dtype']=='INT64' for r in rows))
        self.assertTrue(all(r['effective_tokens'] is None and r['padding_tokens'] is None for r in rows))
        self.assertNotEqual(rows[0]['source_event_ids'],rows[1]['source_event_ids'])
        self.assertEqual(model,before)
        # Same task IDs recur across steps: source event identity, not Task ID, binds input.
        self.assertEqual(kernels[0]['raw']['Task ID'],kernels[2]['raw']['Task ID'])

    def test_entry_ambiguity_bad_shapes_and_unreviewed_sources_stay_unknown(self):
        _,model,kernels,evidence=entry_fixture()
        kernels[0]['status']='ambiguous'
        rows,issues=source.extract_entry_inputs(model,kernels,evidence)
        self.assertEqual(len(rows),1)
        self.assertEqual(issues[0]['reason'],'entry_csv_match_not_unique')
        kernels[0]['status']='matched';kernels[1]['raw']['Input Shapes']='99,64;32;1'
        self.assertEqual(len(source.extract_entry_inputs(model,kernels,evidence)[0]),1)
        kernels[1]['raw']['Input Shapes']='100,64;32;1'
        model['forwards'][0]['cpu_step_ids'].append('other')
        self.assertEqual(len(source.extract_entry_inputs(model,kernels,evidence)[0]),1)
        self.assertEqual(source.entry_source_evidence(model)['status'],'unavailable')

    def test_reviewed_entry_sources_recheck_hashes(self):
        with scratch_directory() as folder:
            p=Path(folder);runtime=dict(runtime_root=str(p),model_fields={'model_type':'test'},parameters={'--tensor-parallel-size':'1'},sources={})
            for key in ('runner','embedding','config'):
                (p/key).write_text('{"vocab_size":100,"hidden_size":64}' if key=='config' else key,encoding='utf-8')
            runtime['sources']['runner']=dict(status='reviewed_source_match',**source.file_info(p/'runner'))
            runtime['model_config']=source.file_info(p/'config')
            contract={'model_type':'test','required_runtime_sources':['runner'],'embedding':{'path':'embedding','sha256':source.file_info(p/'embedding')['sha256']},'scope':'test'}
            (p/'contract.json').write_text(json.dumps(contract),encoding='utf-8')
            with patch.object(source,'ENTRY_CONTRACT',p/'contract.json'):
                evidence=source.entry_source_evidence({'runtime_evidence':runtime})
                self.assertEqual(evidence['status'],'verified')
                (p/'embedding').write_text('changed',encoding='utf-8')
                self.assertEqual(source.entry_source_evidence({'runtime_evidence':runtime})['reason'],'embedding_source_unverified')
                with self.assertRaisesRegex(ValueError,'entry source changed'):
                    source.verify_sources({'sources':{},'entry_contract':evidence})

    def test_graph_api_dedup_reconciliation_and_step_partition(self):
        events=[dict(ph='X',name='AscendCL@aclmdlRIExecuteAsync',ts=10,dur=5,pid=1,tid=1),
                dict(ph='X',name='AscendCL@aclmdlRIExecuteAsync',ts=30,dur=5,pid=1,tid=1)]
        model=dict(rank_id='r',trace_digest='test',events=[dict(source_index=i,cpu_step_ids=['s'+str(i//2)],association_confidence='inferred') for i in range(4)],
            association_chains=[dict(kind='runtime_connection',source_indices=[9,i//2,i],cpu_step_ids=['s'+str(i//2)]) for i in range(4)])
        samples=host_dispatch(events,model)
        self.assertEqual([s['duration_ns'] for s in samples],[5000,5000])
        self.assertTrue(all(len(s['intervals'])==1 for s in samples))
        with scratch_directory() as folder:
            p=Path(folder);supplemental_files(p)
            bundle=source.collect(p,model,[],samples)
            self.assertEqual(bundle['dispatch_reconciliation'][0]['linked_count'],2)
            self.assertEqual(bundle['dispatch_reconciliation'][0]['status'],'equal')

    def test_report_and_multi_rank_cli_export_optional_sources(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            p=Path(folder);profiles=[]
            for rank in range(2):
                root=p/str(rank);root.mkdir();profile,_=test_cli.PipelineTests().make_profile(root)
                supplemental_files(profile)
                trace=profile/'trace_view.json';obj=json.loads(trace.read_text(encoding='utf-8'));obj['traceEvents'][0]['pid']+=rank
                trace.write_text(json.dumps(obj),encoding='utf-8');profiles.append(profile)
            self.assertIn('operator_details.csv',inventory(profiles[0])['candidates'][0]['files'])
            out=p/'single'
            self.assertEqual(main(['report','--profile',str(profiles[0]),'--output',str(out)]),0)
            data=json.loads((out/'report_data.json').read_text(encoding='utf-8'))
            self.assertEqual(data['supplementary']['sources']['host_operators']['row_count'],3)
            self.assertTrue((out/'exporter_free.csv').is_file())
            self.assertEqual(compact_summary(read_report(out/'report_data.json'))['supplementary'][0]['exporter_free'][0]['metrics_us']['Free'],70)
            self.assertIn('supplementary',_prepare(data))
            manifest=p/'manifest.json';manifest.write_text(json.dumps(dict(schema_version=1,run_id='test',workers=1,reference_details=False,
                ranks=[dict(rank_id=str(i),profile=str(profile)) for i,profile in enumerate(profiles)])),encoding='utf-8')
            multi=p/'multi';self.assertEqual(main(['multi-rank','--manifest',str(manifest),'--output',str(multi)]),0)
            result=json.loads((multi/'report_data.json').read_text(encoding='utf-8'))
            self.assertEqual([x['rank_id'] for x in result['supplementary_reports']],['0','1'])
            self.assertTrue((multi/'ranks/1/host_operator_summary.csv').is_file())
            self.assertTrue(all(x['sources']['exporter_free']['rows'][0]['canonical_step_id'] is None for x in result['supplementary_reports']))
