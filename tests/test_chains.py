import unittest
from profiling_analyze.attribution import build_associations
from tests.test_attribution import execute, device, flow


def py(name, start, duration, ident, parent, tid=1):
    return dict(ph='X', name=name, pid=1, tid=tid, ts=start, dur=duration,
                args={'Python id': ident, 'Python parent id': parent})


def chain_fixture():
    events = [py('multiproc_executor.py(1): worker_busy_loop', 0, 100, 1, 0),
              py('model_runner_v1.py(1): execute_model', 1, 9, 2, 1),
              py('model_runner_v1.py(2): sample_tokens', 11, 30, 3, 1),
              py('/deepseek_v4/dspark.py(1): forward', 12, 5, 4, 3),
              py('gpu_model_runner.py(260): __init__', 30, 9, 5, 3),
              py('<built-in method record of Event object at 0xabc>', 32, 1, 6, 5),
              py('gpu_model_runner.py(308): get_output', 45, 10, 10, 0, 2),
              py('<built-in method synchronize of Event object at 0xabc>', 46, 2, 11, 10, 2),
              device(60)] + flow(13, 60)
    return events


class ChainTests(unittest.TestCase):
    def test_unmapped_output_uses_unique_same_thread_loop_without_rescanning(self):
        class CountedEvents(list):
            scans = 0
            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        events = CountedEvents([py('multiproc_executor.py(1): async_output_busy_loop', 0, 100, 1, 0, 2)])
        for n in range(3):
            start = 10 + n * 20
            kernel = device(start + 4, task=n + 1)
            kernel['args']['connection_id'] = n
            events.extend([
                dict(ph='s', cat='async_task_queue', name='enqueue_to_dequeue', pid=1, tid=2, ts=start, id=n),
                dict(ph='f', cat='async_task_queue', name='enqueue_to_dequeue', pid=1, tid=3, ts=start+1, id=n),
                dict(ph='X', name='Dequeue@output', pid=1, tid=3, ts=start+1, dur=3, args={}),
                dict(ph='X', name='AscendCL@record', pid=1, tid=3, ts=start+2, dur=1, args={'connection_id': n}), kernel])
        model = build_associations(events)
        missing = [r for r in model['missing_evidence'] if r['kind'] == 'device_unmapped']
        self.assertEqual(len(missing), 3)
        self.assertTrue(all(r['reason'] == 'async_output_thread_record_outside_step_context_no_python_record_parent_or_request_id' for r in missing))
        self.assertTrue(all('local:event:0' in r['source_event_ids'] for r in missing))
        baseline_scans = events.scans
        events.append(py('multiproc_executor.py(1): async_output_busy_loop', 0, 100, 2, 0, 4))
        events.scans = 0
        self.assertEqual(build_associations(events)['missing_evidence'], model['missing_evidence'])
        self.assertEqual(events.scans, baseline_scans)
        events[-1]['tid'] = 2
        ambiguous = build_associations(events)
        self.assertFalse(any(r['reason'] == 'async_output_thread_record_outside_step_context_no_python_record_parent_or_request_id' for r in ambiguous['missing_evidence']))
        self.assertLessEqual(baseline_scans, 3)

    def test_parent_state_object_chain_not_fifo(self):
        model = build_associations(chain_fixture())
        step = model['steps'][0]
        self.assertEqual(step['output_end_ns'], 55000)
        self.assertEqual(step['association_confidence'], 'inferred')
        self.assertEqual(model['forwards'][0]['cpu_step_ids'], ['local:execute:000'])
        self.assertEqual(model['events'][0]['end_ns'], 63000)
        self.assertEqual(model['metadata']['output_chain_count'], 1)
        self.assertIsNone(step['execute_to_device_end_ns'])

    def test_duplicate_execute_state_blocks_sample(self):
        events = chain_fixture()
        events.append(py('model_runner_v1.py(1): execute_model', 10, .5, 7, 1))
        model = build_associations(events)
        self.assertEqual(model['metadata']['output_chain_count'], 0)
        self.assertTrue(any(i['kind']=='state_conflict' for i in model['missing_evidence']))

    def test_missing_or_reused_python_parent_id_rejected(self):
        events = chain_fixture()
        events[0]['args']['Python id'] = 99
        self.assertEqual(build_associations(events)['metadata']['output_chain_count'], 0)
        events = chain_fixture()
        events.append(dict(events[0]))
        self.assertEqual(build_associations(events)['metadata']['output_chain_count'], 0)

    def test_event_address_rerecord_does_not_blindly_pair(self):
        events = chain_fixture()
        events.append(py('<built-in method record of Event object at 0xabc>', 44, 1, 90, 0))
        model = build_associations(events)
        self.assertEqual(model['metadata']['output_chain_count'], 0)
        self.assertTrue(any(i['kind']=='output_record_unmapped' for i in model['missing_evidence']))
        events[-1]['ts'] = 47
        model = build_associations(events)
        self.assertTrue(any(i['kind']=='output_record_conflict' for i in model['missing_evidence']))

    def test_output_missing_record_explicit_ledger(self):
        events = chain_fixture()
        events[5]['name'] = 'other'
        model = build_associations(events)
        self.assertIsNone(model['steps'][0]['output_end_ns'])
        self.assertTrue(any(i['kind']=='output_record_missing' for i in model['missing_evidence']))

    def test_graph_activation_inferred_not_cpu_window(self):
        events = [execute(), device(20, duration=5)]
        events[1]['name']='MODEL_EXECUTE'
        events[1]['args']['connection_id']=99
        events += [dict(ph='X',name='AscendCL@aclmdlRIExecuteAsync',pid=99,tid=1,ts=2,dur=1,args={'connection_id':99}),
                   py('host',0,10,1,0), device(21, task=1,graph=8),device(40,task=2,graph=8)]
        model=build_associations(events)
        self.assertEqual(model['forwards'][0]['cpu_step_ids'],['local:execute:000'])
        self.assertEqual(model['forwards'][0]['step_association_confidence'],'inferred')
        self.assertEqual(model['events'][-1]['cpu_step_ids'],['local:execute:000'])
        events[4]['ts']=26
        self.assertFalse(build_associations(events)['forwards'][0]['cpu_step_ids'])

    def test_flow_intermediate_preserved_no_timestamp_cross_clock_order(self):
        events=[execute(),device(20)]+flow(2,20)
        events.append(dict(ph='t',cat='async_npu',name='torch_to_npu',pid=7,tid=8,ts=-50,id=1))
        model=build_associations(events)
        self.assertEqual(model['events'][0]['association_confidence'],'evidence_linked')
        self.assertEqual(model['flow_links'][0]['intermediate_event_ids'],['local:event:4'])

    def test_queue_reuse_is_explicitly_rejected(self):
        events=chain_fixture()
        for phase,time in [('s',12),('s',13),('f',15)]:
            events.append(dict(ph=phase,cat='async_task_queue',name='enqueue_to_dequeue',pid=1,tid=1,ts=time,id=55))
        self.assertTrue(any(i['kind']=='queue_flow_ambiguous' for i in build_associations(events)['missing_evidence']))
