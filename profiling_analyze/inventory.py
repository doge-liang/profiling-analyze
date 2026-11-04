"""Bounded input discovery. File/header inspection never certifies a capture."""
import csv
import io
import json
import os
from pathlib import Path

REQUIRED = {'Name','Stream ID','Task ID','Start Time(us)','Duration(us)'}


def _facts(directory):
    files, issues = {}, []
    for name in ('trace_view.json','kernel_details.csv','operator_details.csv','api_statistic.csv','step_trace_time.csv','task_time.csv'):
        path = directory/name
        if path.is_file():
            files[name] = dict(path=str(path.resolve()),size_bytes=path.stat().st_size)
    trace = files.get('trace_view.json')
    if trace:
        with (directory/'trace_view.json').open('rb') as handle:
            prefix=handle.read(4096).decode('utf-8-sig',errors='replace').lstrip()
        trace.update(root_form='array' if prefix.startswith('[') else 'object' if prefix.startswith('{') else 'unknown',
                     inspected_bytes=min(4096,trace['size_bytes']), validation='prefix_only_not_full_json')
        if trace['root_form']=='unknown' or not trace['size_bytes']:
            issues.append('trace_prefix_invalid_or_empty')
    kernel = files.get('kernel_details.csv')
    if kernel:
        with (directory/'kernel_details.csv').open('rb') as handle:
            prefix=handle.read(65536)
        try:
            header=next(csv.reader(io.StringIO(prefix.decode('utf-8-sig',errors='replace')),strict=True),[])
            complete=bool(header) and (b'\n' in prefix or kernel['size_bytes']<=65536)
        except (UnicodeError,csv.Error):
            header,complete=[],False
        missing=sorted(REQUIRED-set(header))
        kernel.update(columns=header,missing_columns=missing,header_inspected=complete,
            signature_columns=[c for c in header if c in ('Input Shapes','Input Data Types','Input Formats','Output Shapes','Output Data Types','Output Formats')],
            counter_columns=[c for c in header if c.startswith(('aic_','aiv_'))],
            validation='header_only_not_rows_or_trace_matching')
        if missing or not complete:
            issues.append('kernel_header_incomplete')
    capabilities={}
    for name in ('operator_details.csv', 'api_statistic.csv', 'step_trace_time.csv', 'task_time.csv'):
        if name not in files:
            continue
        with (directory/name).open('rb') as handle:
            prefix = handle.read(65536)
        try:
            header = next(csv.reader(io.StringIO(prefix.decode('utf-8-sig', errors='replace')), strict=True), [])
        except (UnicodeError, csv.Error):
            header = []
        files[name].update(columns=header, header_inspected=bool(header),
                           validation='header_only_not_rows_or_step_mapping')
    trace_ok=bool(trace and trace['root_form']!='unknown' and trace['size_bytes'])
    csv_ok=bool(kernel and kernel['header_inspected'] and not kernel['missing_columns'])
    for command in ('steps','timeline','communication','stages','copies','report'):
        gaps=[]
        if not trace_ok:gaps.append('trace_view.json')
        if command in ('stages','copies','report') and not csv_ok:gaps.append('kernel_details.csv required columns')
        if command=='stages':gaps.append('supported model config required separately')
        capabilities[command]=dict(status='needs_inputs' if gaps else 'input_files_present',missing=gaps,
            validation='full event/schema/association validation occurs during analysis')
    metadata=[]
    for path in sorted(directory.parent.glob('profiler_info_*.json')):
        row=dict(path=str(path.resolve()),size_bytes=path.stat().st_size)
        if row['size_bytes']<=1024*1024:
            try:
                value=json.loads(path.read_text(encoding='utf-8-sig'))
                row['fields']={key:value.get(key) for key in ('rank_id','torch_npu_version','cann_version')}
            except (ValueError,AttributeError):
                row['issue']='metadata_not_valid_object'
        else:row['issue']='metadata_exceeds_lightweight_budget'
        metadata.append(row)
    from .capture_sources import discover
    return dict(directory=str(directory.resolve()),files=files,capture_metadata=metadata,
        additional_sources=discover(directory),
        capabilities=capabilities,issues=issues,event_count=None,capture_completeness='not_checked')


def inventory(root, *, max_dirs=4096):
    root=Path(root).resolve()
    if not root.is_dir():raise ValueError('Inventory root must be a directory')
    if type(max_dirs) is not int or max_dirs<=0:raise ValueError('max_dirs must be positive')
    ranks=[]
    for count,(current,dirs,files) in enumerate(os.walk(root,followlinks=False),1):
        if count>max_dirs:raise ValueError(f'Inventory exceeded {max_dirs} directories')
        dirs[:]=sorted(d for d in dirs if not d.startswith('.'))
        if {'trace_view.json','kernel_details.csv'} & set(files):
            ranks.append(_facts(Path(current)))
            dirs[:]=[]
    return dict(schema_version='profiling-analyze-inventory/1',root=str(root),
        candidate_count=len(ranks),candidates=ranks,
        inspection_scope='file metadata, trace prefix, CSV header and small capture metadata only',
        limitations=['No complete event scan, step attribution, rank alignment or capture-completeness validation',
                    'No file-content hash is calculated by lightweight inventory'])
