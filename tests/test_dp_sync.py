import copy
import unittest
from pathlib import Path

from profiling_analyze.dp_sync import build_dp_sync, project_sync_pairs, attach_dp_sync
from profiling_analyze.step_alignment import extract_step_records
from tests.test_sync_alignment import extraction_fixture
from tests.support import scratch_directory


def sync_fixture():
    events,model,timing,context=extraction_fixture()
    events.extend([
        dict(ph='X',cat='python_function',name='model_runner_v1.py(1): propose_draft_token_ids',
             ts=50,dur=30,pid=1,tid=2,args={'Python id':9,'Python parent id':5}),
        dict(ph='X',cat='python_function',name='llm_base_proposer.py(1): _propose',
             ts=50,dur=29,pid=1,tid=2,args={'Python id':10,'Python parent id':9}),
    ])
    events[5]['args']['Python parent id']=10
    return events,model,timing,context


class DPSyncTests(unittest.TestCase):
    def test_offline_timeline_labels_host_sync_without_moving_device_events(self):
        from tests.test_timeline import fixture, host, csv_rows
        from profiling_analyze.timeline import analyze
        events,model=fixture()
        for event in events[:5]:event['cat']='python_function'
        model['steps'][0]['execution_contract']='source_confirmed_trace_matched'
        model['runtime_evidence']=dict(sources={k:dict(status='reviewed_source_match') for k in ('runner','proposer')})
        extra=[host('model_runner_v1.py(1): _sync_metadata_across_dp',1,3,100,1),
               host('torch/distributed/distributed_c10d.py(1): all_reduce',1.2,2.5,101,100),
               host('<built-in method wait of Work object>',1.3,2.3,102,101),
               host('model_runner_v1.py(1): propose_draft_token_ids',12,7,103,3),
               host('llm_base_proposer.py(1): _propose',13,5,104,103),
               host('model_runner_v1.py(1): _sync_metadata_across_dp',14,3,105,104),
               host('torch/distributed/distributed_c10d.py(1): all_reduce',14.2,2.5,106,105),
               host('<built-in method wait of Work object>',14.3,2.3,107,106)]
        for event in extra:event['cat']='python_function'
        events.extend(extra)
        before=copy.deepcopy(model)
        with scratch_directory() as folder:
            analyze(events,model,Path(folder))
            rows=csv_rows(Path(folder),'timeline_stages.csv')
            self.assertEqual({r['stage'] for r in rows if r['stage'].startswith('dp_sync_')},{'dp_sync_main','dp_sync_draft'})
            self.assertTrue(all(r['domain']=='host' for r in rows if r['stage'].startswith('dp_sync_')))
        self.assertEqual(model,before)

    def test_local_role_anchors_do_not_require_cross_rank_clock_alignment(self):
        events,model,timing,context=sync_fixture();before=copy.deepcopy(model)
        data=build_dp_sync(events,model)
        self.assertEqual(data['usable_counts'],{'main':1,'draft':1})
        self.assertEqual(data['observed_counts'],{'main':1,'draft':1})
        main,draft=data['anchors']
        self.assertEqual((main['duration_ns'],main['all_reduce_ns'],main['wait_ns']),(20000,18000,15000))
        self.assertTrue(draft['is_draft_model'])
        self.assertEqual(draft['flag_basis'],'reviewed_source_and_parent_path')
        records=extract_step_records(events,model,timing)
        self.assertEqual(records['steps'][0]['sync_pair']['status'],'unavailable')
        self.assertEqual(records['steps'][0]['sync_pair']['local_status'],'available')
        self.assertEqual(model,before)

    def test_invalid_role_paths_and_ambiguous_pairs_are_not_boundaries(self):
        for case in ('source','no_propose','wrong_flag','duplicate','missing_draft','missing_wait','different_thread'):
            with self.subTest(case=case):
                events,model,_,_=sync_fixture()
                if case=='source':model['runtime_evidence']['sources']['proposer']['status']='source_changed_review_required'
                if case=='no_propose':events[8]['name']='model_runner_v1.py(1): unrelated'
                if case=='wrong_flag':events[5]['args']['is_draft_model']=False
                if case=='duplicate':events.append(copy.deepcopy(events[5]))
                if case=='missing_draft':events[5]['name']='model_runner_v1.py(1): other'
                if case=='missing_wait':events[7]['name']='other'
                if case=='different_thread':events[5]['tid']=3
                data=build_dp_sync(events,model)
                self.assertEqual(data['usable_counts'],{'main':0,'draft':0})

    def test_saved_anchor_projection_preserves_raw_host_clock_and_device_bounds(self):
        events,model,timing,context=sync_fixture()
        records=extract_step_records(events,model,timing,sync_context=context)
        pairs={s['step_id']:s['sync_pair'] for s in records['steps']}
        before=copy.deepcopy(pairs)
        data=project_sync_pairs(pairs,'rank0',saved_evidence=True)
        self.assertEqual(data['anchors'][0]['start_ns'],1000)
        detail=dict(steps=[dict(step_id='s0',scope='main',start_ns=999999,end_ns=1009999,duration_ns=10000)],calls=[])
        attach_dp_sync(detail,data)
        self.assertEqual(detail['steps'][0]['start_ns'],999999)
        self.assertEqual(detail['steps'][0]['end_ns'],1009999)
        self.assertEqual(detail['steps'][0]['duration_ns'],10000)
        self.assertEqual(detail['steps'][0]['host_sync_event_id'],'rank0:event:1')
        self.assertEqual(pairs,before)
        bad=copy.deepcopy(pairs);bad['s0']['roles']['main']['all_reduce_calls'][0]['raw_end_ns']=30000
        self.assertEqual(project_sync_pairs(bad,'rank0',saved_evidence=True)['usable_counts'],{'main':0,'draft':0})

    def test_count_is_observed_not_hardcoded_to_35(self):
        events,model,_,_=sync_fixture()
        self.assertEqual(build_dp_sync(events,model)['observed_counts']['draft'],1)
        events[5]['name']='missing'
        data=build_dp_sync(events,model)
        self.assertEqual(data['observed_counts']['draft'],0)
        self.assertEqual(data['usable_counts']['main'],0)
