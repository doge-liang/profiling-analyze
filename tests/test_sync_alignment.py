import copy
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from profiling_analyze.step_alignment import align_steps, extract_step_records
from profiling_analyze.step_selection import select_steps
from profiling_analyze.sync_alignment import synchronization_contexts
from tests.support import scratch_directory


def records(rank, ordinals):
    rows = []
    for local, ordinal in enumerate(ordinals):
        start = ordinal * 100_000_000
        roles = {role:dict(all_reduce_calls=[dict(start_ns=start+a, end_ns=start+b)])
                 for role,a,b in [('main',0,30_000_000),('draft',50_000_000,80_000_000)]}
        rows.append(dict(step_id=f'{rank}:execute:{local:03}', source_event_id=f'{rank}:event:{local}',
                         host_start_ns=start, host_end_ns=start+90_000_000,
                         host_output_end_ns=start+95_000_000, is_first=local==0, model_available=True,
                         match_keys=[], anchors=[], sync_pair=dict(status='available', clock_domain='host-clock',
                             dp_global_ranks=list(range(8)), roles=roles)))
    return dict(steps=rows, control_events=[])


class SyncPairMatchingTests(unittest.TestCase):
    def test_automatic_first_35_without_ids_or_reviewed_mapping(self):
        rs = {str(r):records(str(r),range(35 if r<3 else 45)) for r in range(8)}
        # Delayed returns exceed the former 5 ms threshold; both intervals still overlap.
        rs['7']['steps'][27]['sync_pair']['roles']['main']['all_reduce_calls'][0]['end_ns'] += 16_500_000
        rs['0']['steps'][28]['sync_pair']['roles']['main']['all_reduce_calls'][0]['end_ns'] += 22_140_000
        before = copy.deepcopy(rs)
        result = align_steps(rs,'0')
        self.assertEqual(result['status_counts']['confirmed'],35)
        self.assertEqual(result['status_counts']['unmatched'],50)
        self.assertNotIn('mapping_confirmation',result)
        confirmed = [g for g in result['groups'] if g['status']=='confirmed']
        self.assertTrue(all(g['match_method']=='sync_all_reduce_intervals' for g in confirmed))
        self.assertTrue(all(len(g['rank_steps'])==8 for g in confirmed))
        self.assertEqual([g['rank_steps']['7'] for g in confirmed],[f'7:execute:{i:03}' for i in range(35)])
        self.assertEqual(rs,before)
        rs['0']['control_events']=[dict(start_ns=rs['0']['steps'][34]['host_end_ns'])]
        selection=select_steps(result,rs)
        self.assertEqual(selection['selected_step_count'],33)
        self.assertTrue(next(r for r in selection['rows'] if r['rank_steps'].get('0')=='0:execute:027')['included'])
        self.assertTrue(next(r for r in selection['rows'] if r['rank_steps'].get('0')=='0:execute:028')['included'])

    def test_missing_middle_and_leading_capture_offset_do_not_shift_matches(self):
        rs={'0':records('0',[0,1,2,3,4]),'1':records('1',[1,2,4,5])}
        result=align_steps(rs,'0')
        actual=[g['rank_steps'] for g in result['groups'] if g['status']=='confirmed']
        self.assertEqual(actual,[{'0':'0:execute:001','1':'1:execute:000'},
                                 {'0':'0:execute:002','1':'1:execute:001'},
                                 {'0':'0:execute:004','1':'1:execute:002'}])

    def test_both_roles_positive_overlap_clock_and_group_are_required(self):
        for case in ('draft_disjoint','touch_only','clock','group','unavailable'):
            with self.subTest(case=case):
                rs={'0':records('0',[0]),'1':records('1',[0])}
                p=rs['1']['steps'][0]['sync_pair']
                if case=='draft_disjoint':p['roles']['draft']['all_reduce_calls'][0].update(start_ns=90_000_000,end_ns=99_000_000)
                if case=='touch_only':p['roles']['main']['all_reduce_calls'][0].update(start_ns=30_000_000,end_ns=40_000_000)
                if case=='clock':p['clock_domain']='other-host'
                if case=='group':p['dp_global_ranks']=[8,9]
                if case=='unavailable':p['status']='unavailable'
                self.assertEqual(align_steps(rs,'0')['status_counts']['confirmed'],0)

    def test_ambiguous_intervals_never_pick_first_candidate(self):
        rs={'0':records('0',[0]),'1':records('1',[0,0])}
        result=align_steps(rs,'0')
        self.assertEqual(result['status_counts']['confirmed'],0)
        self.assertEqual(result['status_counts']['ambiguous'],3)

    def test_reviewed_prefix_does_not_reduce_required_rank_set_for_tail(self):
        rs={'0':records('0',[0]),'1':records('1',[0,1]),'2':records('2',[0,1])}
        mapping=dict(schema_version=1,source='user',description='first only',
                     groups=[dict(rank_steps={r:f'{r}:execute:000' for r in rs})])
        result=align_steps(rs,'0',confirmed_mapping=mapping)
        self.assertEqual(result['status_counts']['confirmed'],1)
        self.assertEqual(result['status_counts']['unmatched'],2)

    def test_nonmonotonic_order_becomes_conflict(self):
        rs={'0':records('0',[0,1]),'1':records('1',[0,1])}
        rs['1']['steps'][0]['host_start_ns']=200_000_000
        result=align_steps(rs,'0')
        self.assertEqual(result['status_counts']['conflict'],2)


def extraction_fixture():
    events=[]
    def add(name,start,dur,parent=0):
        i=len(events);events.append(dict(ph='X',cat='python_function',name=name,ts=start,dur=dur,pid=1,tid=2,
                                         args={'Python id':i+1,'Python parent id':parent}))
        return i
    execute=add('model_runner_v1.py(1): execute_model',0,40)
    main=add('model_runner_v1.py(1): _sync_metadata_across_dp',1,20,execute+1)
    ar=add('torch/distributed/distributed_c10d.py(1): all_reduce',2,18,main+1)
    add('<built-in method wait of Work object>',3,15,ar+1)
    sample=add('model_runner_v1.py(2): sample_tokens',50,40)
    draft=add('model_runner_v1.py(1): _sync_metadata_across_dp',51,20,sample+1)
    ar=add('torch/distributed/distributed_c10d.py(1): all_reduce',52,18,draft+1)
    add('<built-in method wait of Work object>',53,15,ar+1)
    model=dict(rank_id='rank0',steps=[dict(cpu_step_id='s0',source_index=execute,sample_event_id=f'rank0:event:{sample}',
                       execution_contract='source_confirmed_trace_matched',sample_association='source_state_machine_inferred')],
               runtime_evidence=dict(sources={k:dict(status='reviewed_source_match') for k in ('runner','proposer')}))
    timing=dict(steps=[dict(step_id='s0',execute_start_ns=0,execute_end_ns=40000,host_duration_ns=90000,
                           source_event_id='rank0:event:0',is_first=True,model_span_ns=1)])
    context=dict(status='available',clock_domain='host',clock_offset_ns=100,dp_global_ranks=[0,1])
    return events,model,timing,context


class SyncPairExtractionTests(unittest.TestCase):
    def test_sample_sync_and_blocking_collective_parent_chains(self):
        events,model,timing,context=extraction_fixture()
        result=extract_step_records(events,model,timing,sync_context=context)
        step=result['steps'][0]
        self.assertEqual([a['role'] for a in step['anchors']],['main','draft'])
        self.assertEqual(result['unresolved_sync_calls'],[])
        self.assertEqual(step['sync_pair']['status'],'available')
        ar=step['sync_pair']['roles']['main']['all_reduce_calls'][0]
        self.assertEqual(ar['start_ns'],2100)
        self.assertEqual(ar['raw_start_ns'],2000)
        self.assertEqual(len(ar['waits']),1)

    def test_missing_wait_duplicate_parent_changed_source_and_clock_block_pair(self):
        for case in ('wait','duplicate_parent','source','clock','bounds'):
            with self.subTest(case=case):
                events,model,timing,context=extraction_fixture()
                if case=='wait':events[3]['name']='other'
                if case=='duplicate_parent':events.append(copy.deepcopy(events[1]))
                if case=='source':model['runtime_evidence']['sources']['runner']['status']='source_changed_review_required'
                if case=='clock':context=None
                if case=='bounds':events[3]['dur']=1000
                result=extract_step_records(events,model,timing,sync_context=context)
                self.assertEqual(result['steps'][0]['sync_pair']['status'],'unavailable')


class SyncClockTests(unittest.TestCase):
    def fixture(self,root):
        ranks=[]
        for rank in range(2):
            parent=root/f'capture{rank}';profile=parent/'ASCEND_PROFILER_OUTPUT';profile.mkdir(parents=True)
            (parent/f'profiler_info_{rank}.json').write_text(json.dumps(dict(rank_id=rank,end_info=dict(collectionTimeEnd=10000+rank,MonotonicTimeEnd=1000))))
            (parent/'profiler_metadata.json').write_text(json.dumps(dict(parallel_group_info={'dp':dict(group_name='dp',group_rank=rank,global_ranks=[0,1])})))
            ranks.append(dict(rank_id=str(rank),profile=str(profile)))
        cluster=root/'cluster_analysis_output';cluster.mkdir()
        with closing(sqlite3.connect(cluster/'cluster_analysis.db')) as c, c:
            c.execute('create table HostInfo(hostUid TEXT,hostName TEXT)')
            c.execute('create table RankDeviceMap(rankId INTEGER,deviceId INTEGER,hostUid TEXT,profilePath TEXT)')
            c.execute("insert into HostInfo values ('host0','fixture-host')")
            for rank in range(2):c.execute('insert into RankDeviceMap values (?,?,?,?)',(rank,rank,'host0',str(root/f'capture{rank}')))
        return dict(ranks=ranks)

    def test_shared_host_export_maps_wall_to_monotonic_without_npu_calibration(self):
        with scratch_directory() as root:
            manifest=self.fixture(Path(root));contexts=synchronization_contexts(manifest)
            self.assertTrue(all(c['status']=='available' for c in contexts.values()))
            self.assertEqual(contexts['0']['clock_domain'],contexts['1']['clock_domain'])
            self.assertEqual(contexts['0']['clock_offset_ns'],-9000)
            self.assertEqual(contexts['1']['clock_offset_ns'],-9001)

    def test_different_hosts_missing_metadata_and_mismatched_dp_groups_do_not_auto_align(self):
        for case in ('host','capture','group','path'):
            with self.subTest(case=case),scratch_directory() as root:
                root=Path(root);manifest=self.fixture(root)
                if case=='host':
                    with closing(sqlite3.connect(root/'cluster_analysis_output/cluster_analysis.db')) as c, c:c.execute("update RankDeviceMap set hostUid='other' where rankId=1")
                if case=='path':
                    with closing(sqlite3.connect(root/'cluster_analysis_output/cluster_analysis.db')) as c, c:c.execute("update RankDeviceMap set profilePath='other_capture' where rankId=1")
                if case=='capture':(root/'capture1/profiler_info_1.json').write_text(json.dumps(dict(rank_id=1)))
                if case=='group':(root/'capture1/profiler_metadata.json').write_text(json.dumps(dict(parallel_group_info={'dp':dict(group_name='dp',group_rank=0,global_ranks=[1,2])})))
                self.assertTrue(all(c['status']=='unavailable' for c in synchronization_contexts(manifest).values()))

    def test_explicit_validated_clock_mapping_supports_other_domains(self):
        with scratch_directory() as root:
            manifest=self.fixture(Path(root));manifest['clock_mapping']=dict(status='validated',domain='shared-clock',description='fixture calibration')
            manifest['ranks'][1]['clock_offset_ns']=42
            contexts=synchronization_contexts(manifest)
            self.assertEqual(contexts['1']['clock_offset_ns'],42)
            self.assertEqual(contexts['1']['clock_domain'],'shared-clock')
