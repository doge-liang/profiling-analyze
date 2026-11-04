import json
import random
import sqlite3
import unittest
from pathlib import Path
from tests.support import scratch_directory
from profiling_analyze.device_identity import resolve_device
from profiling_analyze.supplementary import read_sources, file_info
from profiling_analyze.interval_index import ContainmentIndex
from profiling_analyze.attribution import build_associations
from tests.test_attribution import device


class IdentityTests(unittest.TestCase):
    def test_second_host_and_ambiguous_mapping(self):
        with scratch_directory() as folder:
            root=Path(folder); p=root/'export';p.mkdir()
            (root/'profiler_info_8.json').write_text('{"rank_id":8}')
            db=p/'ascend_pytorch_profiler_8.db'
            with sqlite3.connect(db) as con:
                con.execute('CREATE TABLE RANK_DEVICE_MAP(rankId INTEGER,deviceId INTEGER)')
                con.execute('INSERT INTO RANK_DEVICE_MAP VALUES(8,0)')
            con.close()
            before=file_info(db)
            self.assertEqual(resolve_device(p)['device_id'],0)
            (p/'step_trace_time.csv').write_text('Device_id,Step,Free\n0,,10\n')
            self.assertEqual(read_sources(p)['exporter_free']['status'],'available')
            self.assertEqual(before,file_info(db))
            self.assertFalse(Path(str(db)+'-shm').exists())
            with sqlite3.connect(db) as con:
                con.execute('INSERT INTO RANK_DEVICE_MAP VALUES(8,1)')
            con.close()
            self.assertEqual(resolve_device(p)['status'],'conflict')
            self.assertEqual(read_sources(p)['exporter_free']['status'],'invalid')

    def test_no_mapping_does_not_assume_rank_equals_device(self):
        with scratch_directory() as folder:
            p=Path(folder)/'export';p.mkdir()
            (p.parent/'profiler_info_0.json').write_text('{"rank_id":0}')
            self.assertEqual(resolve_device(p)['status'],'unverified')
            self.assertIsNone(resolve_device(p)['device_id'])

    def test_interval_index_preserves_nested_overlapping_candidates(self):
        rng=random.Random(7)
        records=[(a,a+rng.randrange(1,80),i) for i,a in enumerate(rng.randrange(0,100) for _ in range(300))]
        idx=ContainmentIndex(records)
        for _ in range(200):
            left=rng.randrange(0,180);right=left+rng.randrange(0,30)
            self.assertEqual(sorted(idx.containing(left,right)),sorted(i for a,b,i in records if a<=left and right<=b))

    def test_missing_context_queue_lookup_is_not_quadratic(self):
        class Events(list):
            reads=0
            def __getitem__(self,index):
                self.reads+=1
                return super().__getitem__(index)
        events=Events()
        count=400
        for n in range(count):
            t=n*10
            kernel=device(t+4,task=n)
            kernel['args']['connection_id']=n
            events.extend([
                dict(ph='s',cat='async_task_queue',name='enqueue_to_dequeue',pid=1,tid=2,ts=t,id=n),
                dict(ph='f',cat='async_task_queue',name='enqueue_to_dequeue',pid=1,tid=3,ts=t+1,id=n),
                dict(ph='X',name='Dequeue@op',pid=1,tid=3,ts=t+1,dur=3,args={}),
                dict(ph='X',name='AscendCL@launch',pid=1,tid=3,ts=t+2,dur=1,args={'connection_id':n}),kernel])
        model=build_associations(events)
        self.assertEqual(len(model['events']),count)
        self.assertEqual(len([r for r in model['missing_evidence'] if r['kind']=='device_unmapped']),count)
        self.assertLess(events.reads,100*count)
