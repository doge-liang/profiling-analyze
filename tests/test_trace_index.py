import io
import json
import os
from pathlib import Path
import sqlite3
import tracemalloc
import unittest
from decimal import Decimal

from profiling_analyze.io import load_trace, iter_trace
from profiling_analyze.json_stream import trace_records
from profiling_analyze.trace_index import TraceIndex
from profiling_analyze.attribution import build_associations
from tests.support import scratch_directory
from tests.test_attribution import execute, device, flow


class TraceIndexTests(unittest.TestCase):
    def test_chunk_boundaries_both_roots_decimal_and_full_document_validation(self):
        events=[dict(ph='M',name='metadata',args={'text':'引号"与反斜杠\\'}),execute(),device(15,30)]+flow(2,15)
        encoded=json.dumps(events,ensure_ascii=False).replace('"ts": 15','"ts": 15.000000001')
        expected=json.loads(encoded,parse_float=Decimal)
        for text in (encoded,'{"before":[{"large":true}],"traceEvents":'+encoded+',"after":{"n":1.2e-9}}'):
            for size in (1,7,64,65536):
                actual=[event for _,event,_ in trace_records(io.StringIO(text),chunk_size=size)]
                self.assertEqual(actual,expected)
        for text in (encoded+' garbage',encoded[:-1],'{"traceEvents":'+encoded+',"bad":[1,]}',
                     '{"traceEvents":'+encoded+',"traceEvents":'+encoded+'}', '[{"ts": NaN}]'):
            with self.assertRaises(ValueError):list(trace_records(io.StringIO(text),chunk_size=7))

    def test_index_preserves_ordinals_associations_and_queries(self):
        with scratch_directory() as folder:
            root=Path(folder);source=root/'input'/'trace_view.json';source.parent.mkdir()
            events=[{'ph':'M','name':'meta'},execute(),execute(11,20),device(15,30)]+flow(2,15)
            source.write_text(json.dumps(events),encoding='utf-8')
            expected=build_associations(load_trace(source),'r0')
            with TraceIndex(source,root/'cache'/'trace.sqlite3') as indexed:
                self.assertFalse(indexed.reused)
                self.assertEqual(build_associations(indexed,'r0'),expected)
                self.assertEqual(indexed[-1],events[-1])
                self.assertEqual([i for i,e in indexed.query(phase='X',start_ns=15000,end_ns=16000)],[2,3])
                with self.assertRaises(ValueError):list(indexed.query(max_rows=1))
            with TraceIndex(source,root/'cache'/'trace.sqlite3') as indexed:
                self.assertTrue(indexed.reused)
                self.assertEqual(list(indexed),events)

    def test_changed_bytes_same_size_and_mtime_and_corrupt_cache_rebuild(self):
        with scratch_directory() as folder:
            root=Path(folder);source=root/'input'/'trace_view.json';source.parent.mkdir()
            source.write_text(json.dumps([execute()]),encoding='utf-8')
            dest=root/'cache'/'trace.sqlite3'
            with TraceIndex(source,dest):pass
            stamp=source.stat()
            source.write_text(source.read_text().replace('"ts": 0','"ts": 1'),encoding='utf-8')
            os.utime(source,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
            with TraceIndex(source,dest) as indexed:
                self.assertFalse(indexed.reused);self.assertEqual(indexed[0]['ts'],1)
            db=sqlite3.connect(dest)
            try:
                db.execute("UPDATE events SET payload='{}'");db.commit()
            finally:db.close()
            with TraceIndex(source,dest) as indexed:
                self.assertFalse(indexed.reused);self.assertEqual(indexed[0]['ts'],1)
            source.write_text('[',encoding='utf-8')
            with self.assertRaises(ValueError):TraceIndex(source,dest)
            self.assertFalse(list(dest.parent.glob('*.building')))
            user_file=root/'unrelated.txt';user_file.write_text('keep',encoding='utf-8')
            with self.assertRaises(ValueError):TraceIndex(source,user_file)
            self.assertEqual(user_file.read_text(),'keep')

    def test_stream_and_index_python_memory_do_not_retain_full_json(self):
        with scratch_directory() as folder:
            root=Path(folder);source=root/'input'/'trace_view.json';source.parent.mkdir()
            event=json.dumps(dict(execute(),args={'padding':'x'*8192}))
            with source.open('w',encoding='utf-8') as handle:
                handle.write('[')
                for i in range(1200):handle.write((',' if i else '')+event)
                handle.write(']')
            tracemalloc.start()
            try:
                self.assertEqual(sum(1 for _ in iter_trace(source)),1200)
                with TraceIndex(source,root/'cache'/'trace.sqlite3') as indexed:
                    self.assertEqual(len(indexed),1200)
                    self.assertEqual(sum(1 for _ in indexed),1200)
                _,peak=tracemalloc.get_traced_memory()
            finally:tracemalloc.stop()
            self.assertLess(peak,source.stat().st_size//2)
