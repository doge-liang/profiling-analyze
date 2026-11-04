import gzip
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import unittest
from contextlib import redirect_stdout

from profiling_analyze import capture_sources as sources
from profiling_analyze.__main__ import main
from profiling_analyze.supplementary import verify_sources
from profiling_analyze.workload_html import _prepare
from tests.support import scratch_directory
from tests.test_workload_html import fixture
from tests import test_cli


def frontend(path, events=None):
    if events is None:
        events=[dict(name='/runtime/vllm/v1/engine/detokenizer.py(96): update',
                     cat='python_function', ph='X', pid=5, tid=tid, ts=ts, dur=dur,
                     args={'Python id':i,'Python parent id':None})
                for i,(tid,ts,dur) in enumerate([(1,0,10),(1,2,4),(2,3,5)])]
    with gzip.open(path,'wt',encoding='utf8') as handle:
        json.dump({'traceEvents':events,'baseTimeNanoseconds':1782967788000000000,'displayTimeUnit':'ms'},handle)


def database(path, rank=0):
    con=sqlite3.connect(path)
    con.executescript('''CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY,value TEXT);
        INSERT INTO STRING_IDS VALUES(1,'aic_mac_ratio'),(2,'matmul');
        CREATE TABLE TASK_PMU_INFO(globalTaskId INTEGER,name INTEGER,value NUMERIC);
        INSERT INTO TASK_PMU_INFO VALUES(1,1,25),(2,1,NULL);
        CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER,name INTEGER,waitNs INTEGER);
        INSERT INTO COMPUTE_TASK_INFO VALUES(1,2,50),(2,2,NULL);
        CREATE TABLE TASK(deviceId INTEGER,streamId INTEGER,taskType INTEGER,startNs INTEGER,endNs INTEGER);
        INSERT INTO TASK VALUES(0,1,2,10,20);
        CREATE TABLE RANK_DEVICE_MAP(rankId INTEGER,deviceId INTEGER);
        CREATE TABLE ExpertHotspotInfo(localExpertId INTEGER,rankId INTEGER,visits INTEGER);
        CREATE TABLE ExpertDeploymentInfo(rankId INTEGER,expertList TEXT);''')
    con.execute('INSERT INTO RANK_DEVICE_MAP VALUES(?,0)',(rank,));con.commit();con.close()


def capture(root):
    case=root/'case';profile=case/'rank'/'ASCEND_PROFILER_OUTPUT';profile.mkdir(parents=True)
    (profile/'trace_view.json').write_text('[{"name":"test"}]',encoding='utf8')
    (profile.parent/'profiler_info_0.json').write_text('{"rank_id":0}',encoding='utf8')
    frontend(case/'host.async_llm.1.pt.trace.json.gz')
    database(profile/'ascend_pytorch_profiler_0.db')
    raw=profile.parent/'PROF_1'/'host'/'data';raw.mkdir(parents=True)
    (raw/'aging.additional.mc2_comm_info.slice_0').write_bytes(b'opaque')
    return case,profile


class CaptureSourceTests(unittest.TestCase):
    def test_report_automatically_attaches_sources_without_changing_step_metrics(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);profile,_=test_cli.PipelineTests().make_profile(root)
            self.assertEqual(main(['report','--profile',str(profile),'--output',str(root/'before')]),0)
            frontend(profile/'host.async_llm.1.pt.trace.json.gz')
            database(profile/'ascend_pytorch_profiler_0.db')
            self.assertEqual(main(['report','--profile',str(profile),'--output',str(root/'after')]),0)
            before=json.loads((root/'before/report_data.json').read_text(encoding='utf8'))
            after=json.loads((root/'after/report_data.json').read_text(encoding='utf8'))
            self.assertEqual(before['views'],after['views'])
            capture=after['supplementary']['capture_sources']
            self.assertEqual(capture['frontend'][0]['rows'][0]['count'],2)
            self.assertEqual(capture['databases'][0]['pmu'][0]['raw_sum'],25)
            self.assertTrue((root/'after/frontend_calls.csv').is_file())
            self.assertTrue(any(r['metric']=='前端 Detokenizer 命名调用' and r['status']=='partial' for r in after['supplementary']['missing_data']))

    def test_named_calls_keep_nesting_threads_and_unknown_business_values(self):
        with scratch_directory() as folder:
            path=Path(folder)/'host.gz';frontend(path)
            result=sources.read_frontend(path)
            self.assertEqual(result['event_count'],3)
            self.assertEqual(result['trace_metadata']['baseTimeNanoseconds'],1782967788000000000)
            self.assertEqual(result['calls'][0]['start_ns'],0)  # Do not silently rebase clocks.
            self.assertEqual([(r['count'],r['inclusive_sum_ns'],r['thread_union_ns']) for r in result['rows']],[(2,14000,10000),(1,5000,5000)])
            self.assertIsNone(result['output_tokens']);self.assertIsNone(result['request_id'])
            self.assertTrue(all(r['canonical_step_id'] is None for r in result['calls']))
            self.assertNotIn('calls',sources.compact({'frontend':[result]})['frontend'][0])

    def test_truncated_frontend_cannot_publish_partial_metrics(self):
        with scratch_directory() as folder:
            path=Path(folder)/'host.gz'
            with gzip.open(path,'wt',encoding='utf8') as handle:handle.write('{"traceEvents":[{"name":"x"}],"tail":[1,}')
            result=sources.read_frontend(path)
            self.assertEqual(result['status'],'invalid');self.assertEqual(result['rows'],[])

    def test_database_nulls_empty_tables_and_raw_units(self):
        with scratch_directory() as folder:
            path=Path(folder)/'test.db';database(path);before=path.read_bytes()
            result=sources.read_database(path,'profiler_database')
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual((result['pmu'][0]['record_count'],result['pmu'][0]['numeric_count'],result['pmu'][0]['raw_sum']),(2,1,25))
            self.assertEqual((result['task_wait'][0]['task_count'],result['task_wait'][0]['valid_count'],result['task_wait'][0]['wait_ns_sum']),(2,1,50))
            self.assertEqual(next(t for t in result['tables'] if t['name']=='ExpertHotspotInfo')['status'],'empty')
            self.assertEqual(sources.ledger({'databases':[result]})[1]['status'],'empty')
            Path(str(path)+'-journal').write_bytes(b'pending')
            self.assertEqual(sources.read_database(path,'profiler_database')['status'],'invalid')

    def test_committed_wal_is_read_from_private_snapshot_without_changing_input(self):
        with scratch_directory() as folder:
            path=Path(folder)/'wal.db';database(path)
            con=sqlite3.connect(path);con.execute('PRAGMA journal_mode=WAL');con.execute('PRAGMA wal_autocheckpoint=0')
            con.execute('INSERT INTO TASK_PMU_INFO VALUES(3,1,40)');con.commit()
            before={p.name:p.read_bytes() for p in Path(folder).iterdir()}
            try:
                result=sources.read_database(path,'profiler_database')
                self.assertEqual(result['status'],'available')
                self.assertEqual(result['pmu'][0]['raw_sum'],65)
                self.assertTrue(result['sidecars'])
                self.assertEqual(before,{p.name:p.read_bytes() for p in Path(folder).iterdir()})
            finally:con.close()

    def test_identity_conflict_and_raw_mc2_do_not_create_metrics(self):
        with scratch_directory() as folder:
            case,profile=capture(Path(folder));db=profile/'ascend_pytorch_profiler_0.db'
            con=sqlite3.connect(db);con.execute('UPDATE RANK_DEVICE_MAP SET rankId=7');con.commit();con.close()
            result=sources.collect(profile)
            self.assertEqual(result['databases'][0]['status'],'identity_conflict');self.assertEqual(result['databases'][0]['pmu'],[])
            self.assertIsNone(result['raw_records'][0]['communication_bytes'])
            self.assertEqual(result['raw_records'][0]['status'],'opaque_raw')

    def test_discovery_is_local_and_new_or_mutated_sources_rejected(self):
        with scratch_directory() as folder:
            root=Path(folder);case,profile=capture(root)
            frontend(root/'unrelated.async_llm.2.pt.trace.json.gz')
            result=sources.collect(profile)
            self.assertEqual(len(result['frontend']),1)
            frontend(case/'new.async_llm.2.pt.trace.json.gz')
            with self.assertRaisesRegex(ValueError,'inventory changed'):sources.verify(result)
            (case/'new.async_llm.2.pt.trace.json.gz').unlink()
            (profile.parent/'PROF_1/host/data/aging.additional.mc2_comm_info.slice_0').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):verify_sources({'sources':{},'capture_sources':result})

    def test_cli_exports_reproducibly_and_report_keeps_summary_only(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);case,profile=capture(root)
            raw={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in case.rglob('*') if p.is_file()}
            for output in (root/'a',root/'b'):
                self.assertEqual(main(['sources','--profile',str(case),'--output',str(output)]),0)
                self.assertTrue((output/'capture_sources.html').is_file())
                self.assertTrue((output/'0/frontend_calls.csv').is_file())
            self.assertEqual({str(p.relative_to(root/'a')):p.read_bytes() for p in (root/'a').rglob('*') if p.is_file()},
                             {str(p.relative_to(root/'b')):p.read_bytes() for p in (root/'b').rglob('*') if p.is_file()})
            self.assertEqual(raw,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in case.rglob('*') if p.is_file()})
            report=fixture();bundle=sources.collect(profile);report['supplementary']={'capture_sources':bundle}
            prepared=_prepare(report)
            self.assertNotIn('calls',prepared['supplementary']['capture_sources']['frontend'][0])
            self.assertEqual(len(prepared['supplementary']['capture_sources']['frontend'][0]['rows']),2)

    def test_shared_frontend_is_not_counted_per_rank(self):
        with scratch_directory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder);case,profile=capture(root)
            second=case/'rank2'/'ASCEND_PROFILER_OUTPUT';second.mkdir(parents=True)
            (second/'trace_view.json').write_text('[{"name":"test"}]',encoding='utf8')
            data=sources.analyze(case,root/'out')
            self.assertEqual(len(data['profiles']),2)
            self.assertEqual(data['unique_frontend_source_count'],1)
            self.assertEqual(sum(r['count'] for r in data['frontend_sources'][0]['rows']),3)
