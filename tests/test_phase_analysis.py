import csv
import copy
import json
import sqlite3
from pathlib import Path
import tempfile
import unittest

from profiling_analyze.phase_analysis import build_phases, subtract
from profiling_analyze.device_coverage import task_coverage, collect_metadata
from profiling_analyze.supplementary import file_info, verify_sources


def row(i, a, b, owner='s', kind='AI_CORE', stream='1', scope=None):
    return dict(source_index=i, source_event_id=f'r:event:{i}', owner=owner, scope=scope,
        role_verified=scope is not None, clock_id='device0', stream_id=stream,
        start_ns=a, end_ns=b, raw={'args': {'Task Type': kind, 'Task Id': i}})


def task_file(p, rows):
    p.mkdir(exist_ok=True)
    (p.parent/'profiler_info_0.json').write_text('{"rank_id":0}')
    with sqlite3.connect(p/'ascend_pytorch_profiler_0.db') as db:
        db.execute('CREATE TABLE IF NOT EXISTS RANK_DEVICE_MAP(rankId INTEGER, deviceId INTEGER)')
        db.execute('DELETE FROM RANK_DEVICE_MAP')
        db.execute('INSERT INTO RANK_DEVICE_MAP VALUES(0,0)')
    db.close()
    with (p/'task_time.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Device_id','kernel_type','stream_id','task_id','task_start(us)','task_stop(us)'])
        for r in rows:
            w.writerow([0, r['raw']['args']['Task Type'], r['stream_id'], r['source_index'],
                        r['start_ns']/1000, r['end_ns']/1000])


class CoverageTests(unittest.TestCase):
    def test_free_uses_other_steps_and_streams_but_excludes_wait_envelopes(self):
        rows = [row(1,0,100), row(2,900,1000), row(3,100,400,None,stream='2'),
                row(4,350,700,'other',stream='3'), row(5,0,1000,None,'MODEL_EXECUTE'),
                row(6,700,900,None,'DAVID_EVENT_WAIT')]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'profile'; task_file(p, rows)
            data = task_coverage(p, rows)
            self.assertTrue(data['coverage_verified'])
            s = next(s for s in data['samples'] if s['step_id']=='s')
            self.assertEqual(s['duration_ns'], 200)
            self.assertEqual(s['duration_ns']+s['active_union_ns'],s['window_ns'])
            self.assertEqual(s['intervals'], [dict(start_ns=700,end_ns=900)])

    def test_unknown_type_or_missing_record_cannot_certify_free(self):
        rows = [row(1,0,100), row(2,900,1000), row(3,200,300,None,'NEW_TASK')]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'profile'; task_file(p, rows)
            data = task_coverage(p, rows)
            self.assertFalse(data['coverage_verified'])
            self.assertIsNone(data['samples'][0]['duration_ns'])
            self.assertEqual(data['samples'][0]['candidate_gap_ns'],800)
            task_file(p, rows[:2])
            self.assertFalse(task_coverage(p, rows)['coverage_verified'])

    def test_wrong_device_duplicate_and_mutation_are_not_silently_accepted(self):
        rows = [row(1,0,100), row(2,900,1000)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'profile'; task_file(p, rows)
            coverage = task_coverage(p, rows)
            bundle = dict(sources={}, device_coverage=coverage)
            verify_sources(bundle)
            (p.parent/'profiler_info_0.json').write_text('{"rank_id":1}')
            self.assertFalse(task_coverage(p, rows)['coverage_verified'])
            with self.assertRaisesRegex(ValueError, 'Additional evidence changed'):
                verify_sources(bundle)
            task_file(p, rows + [rows[0]])
            self.assertFalse(task_coverage(p, rows)['coverage_verified'])

    def test_metadata_preserves_raw_driver_without_inventing_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile';p.mkdir()
            meta=p.parent/'PROF_1/device_0';meta.mkdir(parents=True)
            (meta/'info.json.0').write_text(json.dumps(dict(drvVersion=467992,DeviceInfo=[dict(id=0,aic_frequency='1650')])))
            data=collect_metadata(p)
            self.assertEqual(data['records'][0]['driver_version_raw'],467992)
            self.assertNotIn('driver_release',data['records'][0])

    def test_copy_export_alias_requires_matching_trace_name(self):
        rows=[row(1,0,100,kind='MEMCPY_ASYNC')]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile';task_file(p,rows)
            rows[0]['raw']['args']['Task Type']='UBDMA'
            rows[0]['name']='MEMCPY_ASYNC'
            self.assertTrue(task_coverage(p,rows)['coverage_verified'])
            rows[0]['name']='unknown DMA'
            self.assertFalse(task_coverage(p,rows)['coverage_verified'])


class PhaseTests(unittest.TestCase):
    def test_extended_calls_nested_sampling_and_cross_step_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            events,model,_=self.fixture(tmp)
            source=model['runtime_evidence']['sources']['runner']
            model['runtime_evidence']['sources'].update(dspark=source,proposer=source,layer=source)
            def py(name,a,b,ident,parent):
                return dict(ph='X',cat='python_function',pid=1,tid=1,name=name,ts=a,dur=b-a,
                            args={'Python id':ident,'Python parent id':parent})
            events=[py('/model_runner_v1.py(1): execute_model',0,100,1,0),
                    py('/llm_base_proposer.py(2): _run_merged_draft',10,90,2,1),
                    py('/models/deepseek_v4/dspark.py(3): compute_logits',20,65,3,2),
                    py('<built-in method argmax of Tensor object at 0x123>',50,60,4,3),
                    py('/llm_base_proposer.py(5): build_draft_attn_metadata',70,80,5,2),
                    py('/gpu_model_runner.py(6): __init__',90,95,6,1)]
            model['flow_links']=[]
            rows=[]
            for i,(time,scope,owner) in enumerate([(25,None,'s'),(55,'draft','s'),(75,None,'s'),(92,None,'s'),(25,None,'other')]):
                source_index=len(events);events.append(dict(ph='s',name='torch_to_npu',pid=1,tid=1,ts=time))
                rows.append(row(100+i,100000+i*10000,105000+i*10000,scope=scope,owner=owner))
                model['flow_links'].append(dict(source_index=source_index,device_index=100+i,source_event_id=f'r:event:{source_index}'))
            before=copy.deepcopy(model)
            samples,audit=build_phases(events,model,rows,[])
            npu={s['stage']:s for s in samples if s['side']=='npu'}
            self.assertEqual({k:v['duration_ns'] for k,v in npu.items()},dict(draft=5000,sampling_verify=5000,input_prepare=5000))
            self.assertTrue(all(i['model_role']=='draft' for s in npu.values() for i in s['intervals']))
            self.assertFalse(any(s['side']=='host' for s in samples))
            self.assertEqual({u['source_event_id'] for u in audit['unclassified_events']},{'r:event:103','r:event:104'})
            self.assertEqual(model,before)

    def test_role_conflict_remains_unclassified(self):
        with tempfile.TemporaryDirectory() as tmp:
            events,model,rows=self.fixture(tmp)
            rows[1].update(scope='draft',role_verified=True)
            samples,audit=build_phases(events,model,rows,[])
            self.assertFalse(any(s['stage']=='sampling_verify' for s in samples))
            self.assertEqual(audit['excluded_counts']['phase_and_model_membership_conflict'],1)

    def fixture(self, tmp):
        p=Path(tmp)/'runner.py';p.write_text('# reviewed fixture')
        source=dict(status='reviewed_source_match',**file_info(p))
        def ev(name,a,b,py,parent,tid=1):
            return dict(ph='X',name=name,pid=1,tid=tid,ts=a,dur=b-a,cat='python_function',
                        args={'Python id':py,'Python parent id':parent})
        events=[ev('/model_runner_v1.py(1): execute_model',0,100,1,0),
                ev('/model_runner_v1.py(2): _prepare_inputs',10,40,2,1),
                ev('/model_runner_v1.py(3): _sample',50,80,3,1),
                dict(ph='s',name='torch_to_npu',pid=1,tid=1,ts=20),
                dict(ph='s',name='torch_to_npu',pid=1,tid=1,ts=60),
                dict(ph='X',name='AscendCL@aclrtMemcpyAsync',pid=99,tid=1,ts=20,dur=5,args={'Thread Id':1})]
        model=dict(rank_id='r',runtime_evidence={'sources':{'runner':source,'output':source}},
            steps=[dict(source_index=0,cpu_step_id='s')],association_chains=[],
            flow_links=[dict(source_index=3,device_index=10,source_event_id='r:event:3'),
                        dict(source_index=4,device_index=11,source_event_id='r:event:4')])
        rows=[row(10,100000,110000,kind='MEMCPY_ASYNC'),row(11,105000,125000),
              row(12,130000,150000,scope='main')]
        return events,model,rows

    def test_host_excludes_submission_device_uses_flows_not_cpu_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            events,model,rows=self.fixture(tmp)
            samples,audit=build_phases(events,model,rows,[])
            metrics={(s['side'],s['stage']):s['duration_ns'] for s in samples}
            self.assertEqual(metrics,{('host','input_prepare'):25000,('npu','input_prepare'):10000,
                                      ('npu','sampling_verify'):20000,('npu','target'):20000})
            self.assertEqual(len(audit['calls']),2)
            model['flow_links'][0]['source_index']=4
            samples,_=build_phases(events,model,rows,[])
            self.assertNotIn(('npu','input_prepare'),{(s['side'],s['stage']) for s in samples})

    def test_parent_ambiguity_and_source_mutation_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            events,model,rows=self.fixture(tmp)
            events.append(dict(events[1]))
            events[2]['args']['Python parent id']=2
            samples,audit=build_phases(events,model,rows,[])
            self.assertTrue(audit['issues'])
            self.assertFalse(any(s['stage']=='sampling_verify' for s in samples))
            Path(tmp,'runner.py').write_text('changed')
            samples,audit=build_phases(events,model,rows,[])
            self.assertEqual(samples,[])

    def test_interval_subtraction_retains_gaps_and_concurrency(self):
        self.assertEqual(subtract([(0,10),(5,15)],[(2,4),(8,20)]),[[0,2],[4,8]])

    def test_output_wait_and_processing_sum_to_owned_call_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            events,model,rows=self.fixture(tmp)
            events += [dict(ph='X',name='Event.synchronize',pid=1,tid=8,ts=110,dur=20),
                       dict(ph='X',name='/gpu_model_runner.py(308): get_output',pid=1,tid=8,ts=100,dur=50)]
            model['steps'][0].update(output_chain_id='out',output_event_id='r:event:7')
            model['association_chains']=[dict(chain_id='out',kind='output_event_object',cpu_step_ids=['s'],
                source_indices=[0,1,2,6,7],source_event_ids=['r:event:'+str(i) for i in [0,1,2,6,7]])]
            samples,_=build_phases(events,model,rows,[])
            out=next(s for s in samples if s['stage']=='output_return')
            self.assertEqual((out['duration_ns'],out['wait_ns'],out['processing_ns']),(50000,20000,30000))
            model['association_chains'][0]['cpu_step_ids']=['other']
            self.assertFalse(any(s['stage']=='output_return' for s in build_phases(events,model,rows,[])[0]))


if __name__ == '__main__':
    unittest.main()
