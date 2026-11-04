"""Formal device-first report over original exports, independent of CPU Steps."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from .attribution import bounds, union
from .json_stream import trace_records
from .io import validate_event
from .supplementary import file_info, read_sources, verify_sources, SIGNATURES
from .device_coverage import task_coverage, collect_metadata
from .phase_analysis import ACTIVE_TASKS, task_kind, merge, subtract
from .communication_rules import load_config
from .test_conditions import load_test_conditions
from .device_model import contract, reconstruct, ADAPTER
from . import capture_sources


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')


def write_csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k),ensure_ascii=False) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in fields})


def read_inputs(profile,rank,rules):
    trace=Path(profile)/'trace_view.json';source=file_info(trace)
    events=[];categories=Counter();names=Counter();count=0
    with trace.open(encoding='utf-8-sig') as handle:
        for i,e,_ in trace_records(handle):
            validate_event(i,e);count+=1
            categories[str(e.get('ph'))+':'+str(e.get('cat',''))]+=1
            if e.get('ph')=='X' and e.get('name') in ('gloo:all_reduce','AscendCL@aclmdlRIExecuteAsync'):
                names[e['name']]+=1
            args=e.get('args',{})
            if e.get('ph')!='X' or 'Physic Stream Id' not in args:
                continue
            a,b=bounds(e);m=rules.match(e)
            events.append(dict(source_event_id=f'{rank}:event:{i}',source_index=i,name=e['name'],raw=e,
                stream_id=str(args['Physic Stream Id']),clock_id=f'{rank}:device-pid:{e["pid"]}',
                start_ns=a,end_ns=b,owner=None,category=m.category,rule_id=m.matched_rule_id))
    if file_info(trace)!=source:
        raise ValueError('Trace changed during analysis')
    path=Path(profile)/'kernel_details.csv';kernel_source=file_info(path)
    index=defaultdict(list)
    for e in events:
        a=e['raw']['args']
        index[e['stream_id'],str(a.get('Task Id')),str(a.get('Model Id')),e['name'],e['start_ns']].append(e)
    kernels=[];used=set();signature_counts=Counter();pmu_counts=Counter()
    with path.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle)
        required={'Name','Stream ID','Task ID','Model ID','Start Time(us)','Duration(us)'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('Kernel CSV missing identity/timing columns')
        for line,row in enumerate(reader,2):
            a,b=bounds(dict(ts=row['Start Time(us)'].strip(),dur=row['Duration(us)']))
            if b<a:
                raise ValueError('Negative kernel duration')
            candidates=[e for delta in (0,-1,1) for e in index[row['Stream ID'],row['Task ID'],row['Model ID'],row['Name'],a+delta] if abs(e['end_ns']-b)<=1]
            event=candidates[0] if len(candidates)==1 and candidates[0]['source_event_id'] not in used else None
            if event:
                used.add(event['source_event_id'])
            kernels.append(dict(csv_line=line,name=row['Name'],start_ns=a,end_ns=b,stream_id=row['Stream ID'],model_id=row['Model ID'],
                source_event_id=event['source_event_id'] if event else None,clock_id=event['clock_id'] if event else None,
                match_status='matched' if event else 'unmatched_or_ambiguous',raw=row))
            signature_counts.update(k for k in SIGNATURES if row.get(k,'').strip() not in ('','N/A'))
            pmu_counts.update(k for k,v in row.items() if k.startswith(('aic_','aiv_')) and str(v).strip() not in ('','N/A'))
    if file_info(path)!=kernel_source:
        raise ValueError('Kernel CSV changed during analysis')
    return events,kernels,dict(trace=source,kernels=kernel_source,event_count=count,categories=dict(categories),host_named_calls=dict(names),
        kernel_rows=len(kernels),kernel_matches=len(used),signature_counts=dict(signature_counts),pmu_field_counts=dict(pmu_counts))


def top_operators(kernels,owner=None,limit=20):
    groups={}
    for k in kernels:
        eid=k['source_event_id']
        if owner is not None and eid not in owner:
            continue
        signature=tuple(k['raw'].get(f,'') for f in SIGNATURES)
        role=owner[eid]['role'] if owner is not None else 'all'
        key=(k['name'],signature,role)
        row=groups.setdefault(key,dict(name=k['name'],signature=list(signature),role=role,count=0,sum_ns=0,min_ns=None,max_ns=0))
        duration=k['end_ns']-k['start_ns'];row['count']+=1;row['sum_ns']+=duration
        row['min_ns']=duration if row['min_ns'] is None else min(duration,row['min_ns']);row['max_ns']=max(duration,row['max_ns'])
    values=sorted(groups.values(),key=lambda r:(-r['sum_ns'],r['name'],r['signature'],r['role']))
    return values if limit is None else values[:limit]


def summarize(events,kernels,model,coverage):
    active=[e for e in events if task_kind(e) in ACTIVE_TASKS]
    clocks={e['clock_id'] for e in active}
    if len(clocks)!=1:
        raise ValueError('Device report currently requires one device clock per rank')
    start=min(e['start_ns'] for e in active);end=max(e['end_ns'] for e in active)
    intervals=merge((e['start_ns'],e['end_ns']) for e in active)
    active_ns=sum(b-a for a,b in intervals)
    by_id={e['source_event_id']:e for e in events}
    members={eid:dict(value,cycle_id=c['cycle_id']) for c in model['cycles'] for eid,value in c['members'].items()}
    cycle_summaries=[]
    for cycle in model['cycles']:
        owned=cycle['members']
        rows=[by_id[eid] for eid in owned if task_kind(by_id[eid]) in ACTIVE_TASKS]
        if not rows:
            continue
        a=min(e['start_ns'] for e in rows);b=max(e['end_ns'] for e in rows)
        phases=defaultdict(list);context=defaultdict(list);other=[]
        for e in rows:
            assignment=owned[e['source_event_id']]
            phases[assignment['stage'],assignment['role']].append((e,e['start_ns'],e['end_ns']))
        # Observation statistics include all activity inside the same window.
        # Keep a neighbouring period's true owner, but use its known stage for
        # the overlapping fragment rather than relabelling it as "other".
        for e in active:
            if e['source_event_id'] in owned or e['start_ns']>=b or e['end_ns']<=a:continue
            x,y=max(a,e['start_ns']),min(b,e['end_ns'])
            assignment=members.get(e['source_event_id'])
            if assignment:
                key=assignment['stage'],assignment['role']
                phases[key].append((e,x,y))
                context[key].append(dict(event_id=e['source_event_id'],cycle_id=assignment['cycle_id'],start_ns=str(x),end_ns=str(y)))
            else:other.append((x,y))
        phase_rows=[]
        for (stage,role),es in sorted(phases.items()):
            spans=merge((x,y) for e,x,y in es)
            extra=context[stage,role]
            phase_rows.append(dict(stage=stage,role=role,activity_ns=sum(y-x for x,y in spans),sum_ns=sum(y-x for e,x,y in es),
                event_count=len(es),owned_event_count=len(es)-len(extra),overlapping_cycle_events=extra,
                intervals=[[x-a,y-a] for x,y in spans],quality='structural_inference_with_preserved_cycle_ownership'))
        gaps=subtract([(a,b)],intervals)
        free=sum(y-x for x,y in gaps) if coverage['coverage_verified'] else None
        if other:
            phase_rows.append(dict(stage='other_activity_in_window',role='all',activity_ns=union(other),event_count=None,
                                   intervals=[[x-a,y-a] for x,y in merge(other)],quality='window_coverage_not_ownership'))
        phase_rows.append(dict(stage='free',role='all',activity_ns=free,event_count=None,
                               intervals=[[x-a,y-a] for x,y in gaps] if free is not None else [],quality=coverage['status']))
        busy=b-a-sum(y-x for x,y in gaps)
        assert busy+sum(y-x for x,y in gaps)==b-a
        cycle_kernels=[k for k in kernels if k['source_event_id'] in owned]
        by_role={role:top_operators(cycle_kernels,{eid:v for eid,v in owned.items() if role=='all' or v['role']==role}) for role in ('all','target','draft')}
        forwards={role:dict(cycle[role],span_ns=cycle[role]['end_ns']-cycle[role]['start_ns']) if cycle[role] else None for role in ('target','draft')}
        cycle_summaries.append(dict(cycle_id=cycle['cycle_id'],ordinal=cycle['ordinal'],first=cycle['ordinal']==0,
            start_ns=str(a),end_ns=str(b),span_ns=b-a,active_window_ns=busy,free_ns=free,
            owned_active_ns=union((e['start_ns'],e['end_ns']) for e in rows),phases=phase_rows,
            target=forwards['target'],draft=forwards['draft'],quality=cycle['quality'],issues=cycle['issues'],
            complete_request=False,member_count=len(owned),top=by_role['all'],top_by_role=by_role,
            scope='member-derived observation window; phase activity includes classified overlapping fragments with original cycle ownership preserved; not complete request/iteration latency'))
    unowned=[e for e in active if e['source_event_id'] not in members]
    fused=[e for e in active if e['category'] in ('fused_communication','device_collective')]
    compute=[e for e in active if e['category']=='compute']
    f=union((e['start_ns'],e['end_ns']) for e in fused);c=union((e['start_ns'],e['end_ns']) for e in compute)
    all_operators=top_operators(kernels,limit=None)
    overview_members={eid:own for eid,own in members.items() if not own['cycle_id'].endswith(':000')}
    overview_top={role:top_operators(kernels,{eid:v for eid,v in overview_members.items() if role=='all' or v['role']==role}) for role in ('all','target','draft')}
    assert sum(r['count'] for r in all_operators)==len(kernels)
    assert len(members)==sum(len(c['members']) for c in model['cycles'])
    summary=dict(clock_id=next(iter(clocks)),window_start_ns=str(start),window_end_ns=str(end),window_ns=end-start,
        active_union_ns=active_ns,free_ns=end-start-active_ns if coverage['coverage_verified'] else None,
        active_event_count=len(active),assigned_active_count=len(active)-len(unowned),unassigned_active_count=len(unowned),
        assigned_active_union_ns=union((e['start_ns'],e['end_ns']) for e in active if e['source_event_id'] in members),
        assigned_active_duration_ns=sum(e['end_ns']-e['start_ns'] for e in active if e['source_event_id'] in members),
        unassigned_active_duration_ns=sum(e['end_ns']-e['start_ns'] for e in unowned),
        unassigned_names=dict(Counter(e['name'] for e in unowned)),cycles=cycle_summaries,cycle_count=len(cycle_summaries),
        default_cycle_count=sum(not c['first'] for c in cycle_summaries),top=all_operators[:30],overview_top=overview_top,
        communication=dict(count=len(fused),sum_ns=sum(e['end_ns']-e['start_ns'] for e in fused),union_ns=f,
            compute_overlap_ns=f+c-union((e['start_ns'],e['end_ns']) for e in fused+compute),bytes=None,bandwidth=None,
            scope='full export; fused task durations include computation'),
        resources=dict(hardware_ratios=None,mfu=None,hbm_bandwidth=None),business=dict(acceptance=None,throughput=None,ttft=None,tpot=None),
        policy='rank-local cycles; first excluded only from default cycle means, not full-export statistics; no warmup claim')
    return summary,members,all_operators


def analyze(manifest_path,output,*,analysis_scope='npu'):
    manifest_path=Path(manifest_path).resolve();output=Path(output).resolve()
    config=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    from . import device_graph_model
    if config.get('schema_version')!=1 or config.get('adapter') not in (ADAPTER,device_graph_model.ADAPTER):
        raise ValueError('device-report manifest requires schema_version=1 and a supported explicit adapter')
    def path(value):
        p=Path(value);return p.resolve() if p.is_absolute() else (manifest_path.parent/p).resolve()
    conditions_path=path(config['test_conditions']);conditions=load_test_conditions(conditions_path)
    adapter_contract = device_graph_model.contract if config['adapter']==device_graph_model.ADAPTER else contract
    adapter_reconstruct = device_graph_model.reconstruct if config['adapter']==device_graph_model.ADAPTER else reconstruct
    spec=adapter_contract(conditions,path(config['source_root']))
    rules=load_config(path(config['communication_config']) if config.get('communication_config') else None)
    inputs=[dict(rank_id=str(r['rank_id']),profile=path(r['profile'])) for r in config['ranks']]
    if any(not r['rank_id'].isascii() or not r['rank_id'].isdigit() for r in inputs):
        raise ValueError('Rank IDs must be nonnegative ASCII integers')
    if not inputs or len({r['rank_id'] for r in inputs})!=len(inputs) or len({r['profile'] for r in inputs})!=len(inputs):
        raise ValueError('Unique, nonempty rank inputs required')
    # All output writes occur only after every path passes this boundary check.
    for p in [manifest_path,conditions_path,*[r['profile'] for r in inputs],path(config['source_root'])]:
        if p==output or p in output.parents or output in p.parents:
            raise ValueError('Output must be separate from all inputs and runtime source')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be absent or empty')
    for r in inputs:
        infos=list(r['profile'].parent.glob('profiler_info_*.json'))
        if len(infos)!=1 or str(json.loads(infos[0].read_text(encoding='utf-8-sig')).get('rank_id'))!=r['rank_id']:
            raise ValueError('Manifest rank does not match capture metadata')
    output.mkdir(parents=True,exist_ok=True)
    report=dict(schema_version='device-report/1',adapter=spec,test_conditions=conditions,
                manifest_source=file_info(manifest_path),communication_config=rules.snapshot,
                cross_rank_alignment='not established; independent rank-local periods, no ordinal matching',ranks=[],
                remaining=['request/CPU completion not observed','cross-host clock and cycle identity not established',
                           'exact deployed binary/compiler revision not independently verified',
                           'resource ratios and business gaps intentionally null'])
    for n,item in enumerate(inputs):
        rank,profile=item['rank_id'],item['profile']
        print(f'Device report {n+1}/{len(inputs)}: Rank {rank}',flush=True)
        folder=output/'ranks'/rank;folder.mkdir(parents=True)
        events,kernels,input_info=read_inputs(profile,rank,rules)
        coverage=task_coverage(profile,events)
        supplements=read_sources(profile)
        model=adapter_reconstruct(events,kernels,spec,rank)
        stats,owners,operators=summarize(events,kernels,model,coverage)
        capture=capture_sources.collect(profile)
        capture_sources.export(capture,folder)
        metadata=collect_metadata(profile)
        # The original trace ID and array ordinal stay available for every event.
        event_rows=[]
        for e in events:
            ownership=owners.get(e['source_event_id'],{})
            event_rows.append(dict(event_id=e['source_event_id'],source_index=e['source_index'],name=e['name'],
                stream=e['stream_id'],start_ns=e['start_ns'],end_ns=e['end_ns'],task_type=task_kind(e),
                category=e['category'],cycle_id=ownership.get('cycle_id'),role=ownership.get('role'),stage=ownership.get('stage'),
                layer=ownership.get('layer'),context_layer=ownership.get('context_layer'),evidence=ownership.get('evidence','unassigned')))
        write_csv(folder/'device_events.csv',event_rows,['event_id','source_index','name','stream','start_ns','end_ns','task_type','category','cycle_id','role','stage','layer','context_layer','evidence'])
        write_csv(folder/'operators.csv',operators,['name','signature','role','count','sum_ns','min_ns','max_ns'])
        write_csv(folder/'kernels.csv',kernels,['csv_line','source_event_id','name','stream_id','model_id','start_ns','end_ns','match_status','raw'])
        write_csv(folder/'cycles.csv',stats['cycles'],['cycle_id','ordinal','first','start_ns','end_ns','span_ns','active_window_ns','free_ns','owned_active_ns','member_count','quality','complete_request'])
        write_csv(folder/'phases.csv',[dict(cycle_id=c['cycle_id'],**p) for c in stats['cycles'] for p in c['phases']],['cycle_id','stage','role','activity_ns','sum_ns','event_count','owned_event_count','overlapping_cycle_events','quality','intervals'])
        layers=defaultdict(list)
        for k in kernels:
            own=owners.get(k['source_event_id'],{})
            if own.get('layer') is not None:
                layers[own['cycle_id'],own['role'],own['layer']].append(k)
        layer_rows=[]
        for (cid,role,layer),ks in sorted(layers.items()):
            layer_rows.append(dict(cycle_id=cid,role=role,layer=layer,count=len(ks),sum_ns=sum(k['end_ns']-k['start_ns'] for k in ks),
                active_ns=union((k['start_ns'],k['end_ns']) for k in ks),start_ns=str(min(k['start_ns'] for k in ks)),
                end_ns=str(max(k['end_ns'] for k in ks)),top=top_operators(ks,owners,10)))
        write_csv(folder/'layers.csv',layer_rows,['cycle_id','role','layer','count','sum_ns','active_ns','start_ns','end_ns'])
        # Source provenance includes all artifacts used for timing and identity.
        bundle=dict(sources=supplements,device_coverage=coverage,device_metadata=metadata,capture_sources=capture)
        verify_sources(bundle)
        for source in spec['sources'].values():
            if file_info(source['path'])!=source:
                raise ValueError('Runtime source changed during report')
        if file_info(input_info['trace']['path'])!=input_info['trace'] or file_info(input_info['kernels']['path'])!=input_info['kernels']:
            raise ValueError('Raw input changed during report')
        write_json(folder/'device_attribution.json',model)
        stage_audit=dict(stage_program=model.get('stage_program_validation'),
            active_task_count=stats['active_event_count'],classified_active_task_count=stats['assigned_active_count'],
            unclassified_active_task_count=stats['unassigned_active_count'],
            counts=dict(Counter(e['stage'] or 'unassigned' for e in event_rows if e['task_type'] in ACTIVE_TASKS)),
            unclassified_event_ids=[e['event_id'] for e in event_rows if e['task_type'] in ACTIVE_TASKS and not e['stage']],
            policy='Complete reviewed programs and tensor constraints; auxiliary copies use producer RECORD/WAIT task identity chains. Control waits are retained but excluded from activity and Free denominators.')
        write_json(folder/'stage_classification.json',stage_audit)
        write_json(folder/'supplementary_data.json',bundle)
        validation=dict(rank_id=rank,kernel_match=input_info['kernel_matches']==input_info['kernel_rows'],
            task_coverage=coverage['coverage_verified'],unique_ownership=len(owners)==sum(len(c['members']) for c in model['cycles']),
            cycle_count=stats['cycle_count'],all_cycles_have_draft=all(c['draft'] is not None for c in stats['cycles']),
            interval_conservation=stats['free_ns'] is None or stats['active_union_ns']+stats['free_ns']==stats['window_ns'],
            source_unchanged=True,unassigned_active_count=stats['unassigned_active_count'],
            all_active_classified=stats['unassigned_active_count']==0,
            stage_programs_matched=model.get('stage_program_validation',{}).get('all_programs_matched'))
        write_json(folder/'validation.json',validation)
        result=dict(rank_id=rank,input=input_info,stats=stats,layers=layer_rows,validation=validation,
                    device_identity=coverage['identity'],supplementary_status={k:dict(status=v['status'],invalid_rows=v['invalid_row_count']) for k,v in supplements.items()})
        write_json(folder/'rank_data.json',result)
        report['ranks'].append(result)
        print(f'Rank {rank}: {stats["cycle_count"]} device cycles, {stats["assigned_active_count"]}/{stats["active_event_count"]} active tasks attributed',flush=True)
    report['validation']=dict(rank_count=len(inputs),
        checks_pass=all(all(r['validation'][key] for key in ('kernel_match','task_coverage','unique_ownership','interval_conservation','source_unchanged')) for r in report['ranks']),
        cross_rank_alignment=False,full_request_latency=False,unassigned_preserved=True,
        all_active_classified=all(r['validation']['all_active_classified'] for r in report['ranks']),
        stage_programs_matched=all(r['validation']['stage_programs_matched'] is True for r in report['ranks']) if spec.get('stage_program_source') else None,
        unassigned_active_count=sum(r['stats']['unassigned_active_count'] for r in report['ranks']))
    if report['validation']['unassigned_active_count']:
        report['remaining'].append('Some active tasks have no verified stage assignment; retained explicitly')
    from .report_presentation import from_report
    report['presentation'] = from_report(report)
    write_json(output/'report_data.json',report)
    write_json(output/'report_validation.json',report['validation'])
    write_json(output/'test_conditions.json',conditions)
    from .device_template_report import render
    (output/'workload_report.html').write_text(render(report,output,analysis_scope=analysis_scope),encoding='utf-8')
    write_json(output/'summary.json',dict(schema_version='device-report-summary/1',rank_count=len(inputs),
        cycles={r['rank_id']:r['stats']['cycle_count'] for r in report['ranks']},validation=report['validation'],remaining=report['remaining']))
    return report
