"""Resolve process-global rank to local device from capture metadata, never modulo."""
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path


def resolve_device(profile):
    from .supplementary import file_info
    profile = Path(profile)
    result = dict(status='unverified', rank_id=None, device_id=None, sources=[], mappings=[], issues=[])
    infos = list(profile.parent.glob('profiler_info_*.json'))
    if len(infos) != 1:
        result['issues'].append('rank_metadata_not_unique')
        return result
    result['sources'].append(file_info(infos[0]))
    try:
        rank = json.loads(infos[0].read_text(encoding='utf-8-sig'))['rank_id']
        if type(rank) is not int or rank < 0:
            raise ValueError('invalid rank')
        result['rank_id'] = rank
        for db in sorted(profile.glob('ascend_pytorch_profiler_*.db')):
            wal, journal = Path(str(db)+'-wal'), Path(str(db)+'-journal')
            if journal.exists() and journal.stat().st_size:
                raise ValueError('uncheckpointed_rollback_journal')
            result['sources'].append(file_info(db))
            if wal.exists():
                result['sources'].append(file_info(wal))
            with tempfile.TemporaryDirectory(prefix='profiling-identity-') as temp:
                if wal.exists() and wal.stat().st_size:
                    copied = Path(temp)/'capture.db'
                    shutil.copyfile(db, copied)
                    shutil.copyfile(wal, Path(str(copied)+'-wal'))
                    uri = copied.as_uri()+'?mode=ro'
                else:
                    uri = db.resolve().as_uri()+'?mode=ro&immutable=1'
                con = sqlite3.connect(uri, uri=True)
                try:
                    con.execute('PRAGMA query_only=ON')
                    con.execute('PRAGMA trusted_schema=OFF')
                    exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='RANK_DEVICE_MAP'").fetchone()
                    if exists:
                        result['mappings'].extend(dict(rank_id=r, device_id=d) for r, d in con.execute('SELECT rankId,deviceId FROM RANK_DEVICE_MAP'))
                finally:
                    con.close()
        for source in result['sources']:
            if file_info(source['path']) != source:
                raise ValueError('identity_source_changed')
        matched = {m['device_id'] for m in result['mappings'] if m['rank_id'] == rank}
        if len(matched) == 1 and all(type(d) is int and d >= 0 for d in matched):
            result.update(status='verified', device_id=next(iter(matched)))
        elif result['mappings']:
            result.update(status='conflict', issues=['rank_device_mapping_missing_or_ambiguous'])
        else:
            result['issues'].append('rank_device_mapping_not_collected')
    except (ValueError, KeyError, TypeError, sqlite3.Error, OSError) as exc:
        result.update(status='conflict', device_id=None, issues=[str(exc)])
    return result
