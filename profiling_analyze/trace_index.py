"""Disposable SQLite trace index with byte-hash verified reuse and stable ordinals.

Input files are read only. Atomic builds never publish a partial index. Reads
retain Decimal timestamps; indexes do not infer steps or filter association input.
"""
from collections import OrderedDict
from collections.abc import Sequence
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import math
from urllib.parse import quote

from .io import validate_event
from .json_stream import trace_records

SCHEMA = 'profiling-analyze-trace-index/1'


def file_identity(path):
    path = Path(path).resolve()
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Trace changed while hashing')
    return dict(path=str(path), size_bytes=after.st_size, sha256=digest.hexdigest())


def cache_path(source, cache_dir):
    key = hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()[:32]
    return Path(cache_dir) / (key + '.sqlite3')


def _connect(path):
    con = sqlite3.connect('file:'+quote(str(Path(path).resolve()), safe='/')+'?mode=ro', uri=True, timeout=5)
    con.execute('PRAGMA query_only=ON')
    return con


def _build(source, destination, identity):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix=destination.name+'.', suffix='.building', dir=destination.parent)
    os.close(fd)
    temporary = Path(raw_path)
    con = None
    try:
        con = sqlite3.connect(temporary, timeout=5)
        con.execute('PRAGMA cache_size=-8192')
        con.execute('CREATE TABLE events (ordinal INTEGER PRIMARY KEY, phase TEXT, name TEXT, start_ns INTEGER, end_ns INTEGER, payload TEXT NOT NULL)')
        con.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        count = 0
        with source.open(encoding='utf-8-sig') as handle:
            for index, event, raw in trace_records(handle):
                validate_event(index, event)
                start = end = None
                if event.get('ph') in ('X','s','t','f'):
                    start = int(Decimal(str(event['ts']))*1000)
                    end = start + int(Decimal(str(event.get('dur',0)))*1000)
                con.execute('INSERT INTO events VALUES (?,?,?,?,?,?)',
                    (index, event.get('ph') if isinstance(event.get('ph'),str) else None,
                     event.get('name') if isinstance(event.get('name'),str) else None, start, end, raw))
                count += 1
        if file_identity(source) != identity:
            raise ValueError('Trace changed during index construction')
        con.execute('CREATE INDEX event_time ON events(start_ns, end_ns)')
        con.execute('CREATE INDEX event_name ON events(name, ordinal)')
        con.execute('CREATE INDEX event_phase ON events(phase, ordinal)')
        metadata = dict(schema_version=SCHEMA, source=identity, event_count=count,
                        event_identity='original array ordinal; never renumber filtered records')
        con.execute('INSERT INTO metadata VALUES (?,?)', ('index',json.dumps(metadata)))
        con.commit()
        con.close()
        con = None
        os.replace(temporary, destination)
        # Detect accidental sidecar edits as well as source changes on reuse.
        stamp = destination.with_suffix(destination.suffix+'.json')
        content = dict(metadata, index_sha256=file_identity(destination)['sha256'])
        stamp_tmp = Path(str(temporary)+'.json')
        try:
            stamp_tmp.write_text(json.dumps(content,indent=2)+'\n',encoding='utf-8')
            os.replace(stamp_tmp,stamp)
        finally:
            stamp_tmp.unlink(missing_ok=True)
        return metadata
    finally:
        if con is not None:
            con.close()
        temporary.unlink(missing_ok=True)


class TraceIndex(Sequence):
    """Read-only sequence. Iteration is streaming; random reads use a bounded LRU."""
    def __init__(self, source, path):
        source, self.path = Path(source).resolve(), Path(path).resolve()
        if self.path == source or source.parent == self.path.parent or source.parent in self.path.parents:
            raise ValueError('Trace index must be outside the profiling input directory')
        identity = file_identity(source)
        self.reused = False
        stamp = self.path.with_suffix(self.path.suffix+'.json')
        if self.path.exists() and not stamp.is_file():
            raise ValueError('Existing index path has no ownership metadata; choose a new index path')
        if self.path.is_file() and stamp.is_file():
            try:
                metadata = json.loads(stamp.read_text(encoding='utf-8'))
                self.reused = (metadata.get('schema_version') == SCHEMA and metadata.get('source') == identity
                    and metadata.get('index_sha256') == file_identity(self.path)['sha256'])
            except TimeoutError:
                raise
            except (ValueError, OSError):
                self.reused = False
        if not self.reused:
            _build(source, self.path, identity)
        self.con = _connect(self.path)
        self.metadata = json.loads(self.con.execute('SELECT value FROM metadata WHERE key=?',('index',)).fetchone()[0])
        self._length = self.metadata['event_count']
        self._cache = OrderedDict()
        self._cache_bytes = 0

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        if not isinstance(index, int):
            raise TypeError('Event ordinal must be an integer')
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index not in self._cache:
            row = self.con.execute('SELECT payload FROM events WHERE ordinal=?',(index,)).fetchone()
            value = json.loads(row[0],parse_float=Decimal)
            size = len(row[0])*4
            if size>8*1024*1024:
                return value
            self._cache[index] = (value,size)
            self._cache_bytes += size
            while len(self._cache)>512 or self._cache_bytes>8*1024*1024:
                _,(_,removed) = self._cache.popitem(last=False)
                self._cache_bytes -= removed
        self._cache.move_to_end(index)
        return self._cache[index][0]

    def __iter__(self):
        cursor = self.con.execute('SELECT payload FROM events ORDER BY ordinal')
        try:
            for (raw,) in cursor:
                yield json.loads(raw,parse_float=Decimal)
        finally:
            cursor.close()

    def query(self, *, name=None, phase=None, start_ns=None, end_ns=None, max_rows=10000, timeout_s=10):
        """Yield (source ordinal, event); windows are coverage filters, not ownership."""
        if type(max_rows) is not int or max_rows <= 0:
            raise ValueError('max_rows must be a positive integer')
        if not isinstance(timeout_s,(int,float)) or not math.isfinite(timeout_s) or timeout_s<=0:
            raise ValueError('timeout_s must be finite and positive')
        if (start_ns is None) != (end_ns is None) or (start_ns is not None and end_ns<=start_ns):
            raise ValueError('Supply a positive complete time window')
        where, args = [], []
        for column, value in (('name',name),('phase',phase)):
            if value is not None:
                where.append(column+'=?');args.append(value)
        if start_ns is not None:
            where.append('start_ns < ? AND (end_ns > ? OR (end_ns=start_ns AND start_ns>=?))')
            args.extend((end_ns,start_ns,start_ns))
        clause = ' WHERE '+' AND '.join(where) if where else ''
        deadline=time.monotonic()+timeout_s
        self.con.set_progress_handler(lambda:int(time.monotonic()>=deadline),1000)
        cursor=None
        try:
            count = self.con.execute('SELECT COUNT(*) FROM events'+clause,args).fetchone()[0]
            if count > max_rows:
                raise ValueError(f'Index query exceeds {max_rows} rows; narrow the query')
            cursor = self.con.execute('SELECT ordinal,payload FROM events'+clause+' ORDER BY ordinal',args)
            for index, raw in cursor:
                if time.monotonic()>=deadline:raise ValueError('Index query exceeded its deadline')
                yield index,json.loads(raw,parse_float=Decimal)
        except sqlite3.OperationalError as exc:
            if 'interrupted' in str(exc):raise ValueError('Index query exceeded its deadline') from exc
            raise
        finally:
            if cursor is not None:cursor.close()
            self.con.set_progress_handler(None,0)

    def close(self):
        self._cache.clear()
        self._cache_bytes=0
        self.con.close()

    def verify_source(self):
        if file_identity(self.metadata['source']['path']) != self.metadata['source']:
            raise ValueError('Trace changed while the index was in use')

    def __enter__(self):
        return self

    def __exit__(self,*args):
        try:
            if args[0] is None:self.verify_source()
        finally:self.close()
