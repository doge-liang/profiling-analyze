"""Presentation evidence from report CSVs, with stable integer-relative timestamps."""
import csv
import json
import math
from pathlib import Path
from .supplementary import file_info, SIGNATURES
from .phase_analysis import ACTIVE_TASKS

SCHEMA='device-visual/1'
PMU_FIELDS=('aic_mac_ratio','aiv_vec_ratio','aic_mte2_ratio','aiv_mte2_ratio')


def variant_key(name,signature):
    return json.dumps([name,signature],ensure_ascii=False,separators=(',',':'))


def build_rank_visual(folder,rank):
    folder=Path(folder)
    def identities():
        return [dict(file_info(folder/name),path=name) for name in ('device_events.csv','kernels.csv')]
    sources=identities()
    cache=folder/'visual_metadata.json';asset=folder/'visual_data.js'
    if cache.exists() and asset.exists():
        saved=json.loads(cache.read_text(encoding='utf-8'))
        if (saved.get('schema_version')==SCHEMA and saved.get('sources')==sources
                and saved.get('kernel_count')==rank['input']['kernel_rows']
                and saved.get('active_event_count')==rank['stats']['active_event_count']
                and saved.get('asset_sha256')==file_info(asset)['sha256']):
            return saved
    print('Preparing task Tracing and PMU views for Rank '+rank['rank_id'],flush=True)
    rows=[];owners={};names=[];name_ids={}
    def name_id(name):
        if name not in name_ids:
            name_ids[name]=len(names);names.append(name)
        return name_ids[name]
    with (folder/'device_events.csv').open(encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle):
            owners[row['event_id']]=(row['cycle_id'],row['role'],row['layer'])
            rows.append(row)
    origin=min(int(row['start_ns']) for row in rows)
    events=[]
    for row in rows:
        events.append([int(row['start_ns'])-origin,int(row['end_ns'])-int(row['start_ns']),
            row['stream'],name_id(row['name']),int(row['source_index']),row['cycle_id'] or None,
            row['role'] or None,row['stage'] or None,row['task_type'],row['layer'] if row['layer']!='' else None])
    events.sort(key=lambda e:(e[0],e[4]))
    stats=rank['stats']
    wanted={}
    top_lists=[stats['top'],*stats['overview_top'].values()]
    for cycle in stats['cycles']:
        top_lists.extend(cycle['top_by_role'].values())
    top_lists.extend(layer['top'] for layer in rank['layers'])
    for group in top_lists:
        for op in group:
            wanted[variant_key(op['name'],op['signature'])]=(op['name'],op['signature'])
    keys=sorted(wanted)
    ids={key:i for i,key in enumerate(keys)}
    totals={};pmu={};kernel_count=0
    with (folder/'kernels.csv').open(encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle):
            kernel_count+=1
            cycle,role,_=owners.get(row['source_event_id'],('', '', ''))
            if not cycle or not role:
                continue
            duration=int(row['end_ns'])-int(row['start_ns'])
            total=totals.setdefault(cycle,{'all':0,'target':0,'draft':0})
            total['all']+=duration;total[role]=total.get(role,0)+duration
            raw=json.loads(row['raw'])
            signature=[raw.get(field,'') for field in SIGNATURES]
            key=variant_key(row['name'],signature)
            if key not in ids:
                continue
            entry=pmu.setdefault(cycle,{}).setdefault(role+':'+str(ids[key]),[[0.0,0,None,None] for _ in PMU_FIELDS])
            for i,field in enumerate(PMU_FIELDS):
                try:value=float(raw.get(field,''))
                except (ValueError,TypeError):continue
                if not math.isfinite(value) or value<0:continue
                bucket=entry[i];bucket[0]+=value;bucket[1]+=1
                bucket[2]=value if bucket[2] is None else min(bucket[2],value)
                bucket[3]=value if bucket[3] is None else max(bucket[3],value)
    if identities()!=sources:
        raise ValueError('Report CSV changed during visual evidence preparation')
    if kernel_count!=rank['input']['kernel_rows'] or sum(e[8] in ACTIVE_TASKS for e in events)!=stats['active_event_count']:
        raise ValueError('Visual evidence row counts do not match the report')
    data=dict(schema_version=SCHEMA,rank_id=rank['rank_id'],origin_ns=str(origin),names=names,events=events,
        event_columns=['start_relative_ns','duration_ns','stream','name_id','source_index','cycle_id','role','stage','task_type','layer'],
        active_task_types=sorted(ACTIVE_TASKS),variants=[wanted[key] for key in keys],pmu_fields=list(PMU_FIELDS),
        pmu=pmu,kernel_totals=totals,pmu_policy='Arithmetic mean of available exported values for the exact operator signature; not whole-device utilization',
        timeline_policy='Display by interval intersection; ownership remains unchanged; exports preserve full task durations')
    encoded=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('&','\\u0026')
    asset.write_text('window.registerDeviceVisual('+json.dumps(rank['rank_id'])+','+encoded+');',encoding='utf-8')
    metadata=dict(schema_version=SCHEMA,sources=sources,event_count=len(events),kernel_count=kernel_count,
                  active_event_count=sum(e[8] in ACTIVE_TASKS for e in events),
                  asset_sha256=file_info(asset)['sha256'],origin_ns=str(origin),pmu_fields=list(PMU_FIELDS))
    cache.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    return metadata
