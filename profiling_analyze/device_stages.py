"""Reviewed DSpark programs outside the model-body forward boundaries."""
import bisect
import json
from collections import defaultdict
from pathlib import Path
from .phase_analysis import ACTIVE_TASKS, task_kind
from .supplementary import file_info


def stage_contract(reviewed, root, contract_path):
    name=reviewed.get('device_stage_program')
    if not name:
        return None,{}
    path=Path(contract_path).parent/name
    program=json.loads(path.read_text(encoding='utf-8'))
    if program.get('schema_version')!=1 or program.get('id')!='deepseek_v4_dspark_stages_v1':
        raise ValueError('Unsupported device stage program')
    sources={}
    for relative,digest in program['files'].items():
        source=file_info(Path(root)/relative)
        if source['sha256']!=digest:
            raise ValueError('Unreviewed source revision for device stages: '+relative)
        sources['stages:'+relative]=source
    return file_info(path),sources


def extend_stages(events,kernels,model):
    source=model['adapter'].get('stage_program_source')
    if not source:
        return model
    if file_info(source['path'])!=source:
        raise ValueError('Stage program changed after source validation')
    program=json.loads(Path(source['path']).read_text(encoding='utf-8'))
    spec=model['adapter']
    from .device_model import shapes, MATMUL, EMBED
    kernel={k['source_event_id']:k for k in kernels if k['source_event_id']}
    streams=defaultdict(list);all_streams=defaultdict(list);task_ids=defaultdict(list)
    for e in events:
        all_streams[e['clock_id'],e['stream_id']].append(e)
        if task_kind(e) in ACTIVE_TASKS:
            streams[e['clock_id'],e['stream_id']].append(e)
        tid=e['raw'].get('args',{}).get('Task Id')
        if tid is not None:task_ids[e['clock_id'],str(tid)].append(e)
    for rows in [*streams.values(),*all_streams.values()]:
        rows.sort(key=lambda e:(e['start_ns'],e['source_index']))
    starts={key:[e['start_ns'] for e in rows] for key,rows in streams.items()}
    used={eid:c['cycle_id'] for c in model['cycles'] for eid in c['members']}
    audit=[]

    def names(rows):return [e['name'] for e in rows]
    def signature(e,field):return shapes(kernel.get(e['source_event_id'],{}).get('raw',{}).get(field,''))
    def vocab(e,hidden):
        ins=signature(e,'Input Shapes');outs=signature(e,'Output Shapes')
        return e['name']==MATMUL and len(ins)>=2 and ins[1]==(spec['vocab_size'],hidden) and bool(outs) and outs[0][-1:]==(spec['vocab_size'],)
    def put(c,rows,stage,role,evidence,context_layer=None):
        if any(used.get(e['source_event_id'],c['cycle_id'])!=c['cycle_id'] for e in rows):
            c['issues'].append(dict(reason='stage_program_cross_cycle_conflict',stage=stage));return False
        for e in rows:
            eid=e['source_event_id'];old=c['members'].get(eid)
            if old and old['role']!=role:
                raise ValueError('Reviewed stage program conflicts with existing model role')
            c['members'][eid]=dict(stage=stage,role=role,evidence=evidence,layer=None)
            if context_layer is not None:c['members'][eid]['context_layer']=context_layer
            used[eid]=c['cycle_id']
        return True

    def output_copy(c,producer,role):
        # The runtime assigns consecutive task IDs across these two streams.
        # Match RECORD -> WAIT -> COPY -> RECORD by identity, not timing proximity.
        full=all_streams[c['clock_id'],producer['stream_id']]
        index=next((i for i,e in enumerate(full) if e['source_event_id']==producer['source_event_id']),None)
        if index is None or index+1>=len(full):return False
        record=full[index+1]
        if record['name']!='DAVID_EVENT_RECORD':return False
        try:tid=int(record['raw']['args']['Task Id'])
        except (KeyError,TypeError,ValueError):return False
        skipped=[];skipped_streams=[];first_id=tid+1
        while True:
            first=task_ids.get((c['clock_id'],str(first_id)),[])
            if len(first)!=1:return False
            if first[0]['name']!='DAVID_EVENT_RECORD':break
            if first[0]['stream_id']==record['stream_id']:return False
            skipped.append(first[0]['source_event_id']);skipped_streams.append(first[0]['stream_id']);first_id+=1
        has_wait=first[0]['name']=='DAVID_EVENT_WAIT'
        chain=[]
        if has_wait:
            wait=first[0];chain.append(wait);next_id=first_id+1
            # Other output streams can submit a control RECORD between WAIT
            # and COPY. Account for each identity; never skip active work or
            # a task on either participating stream.
            while True:
                candidates=task_ids.get((c['clock_id'],str(next_id)),[])
                if len(candidates)!=1:return False
                e=candidates[0]
                if e['name']=='MEMCPY_ASYNC' and e['stream_id']==wait['stream_id']:
                    chain.append(e);break
                if e['name']!='DAVID_EVENT_RECORD' or e['stream_id'] in (record['stream_id'],wait['stream_id']):return False
                skipped.append(e['source_event_id']);skipped_streams.append(e['stream_id']);next_id+=1
        else:
            if first[0]['name']!='MEMCPY_ASYNC':return False
            chain.append(first[0]);next_id=first_id
        copy_stream=chain[-1]['stream_id'];next_id+=1
        while True:
            candidates=task_ids.get((c['clock_id'],str(next_id)),[])
            if len(candidates)!=1 or candidates[0]['name']!='DAVID_EVENT_RECORD':return False
            e=candidates[0]
            if e['stream_id']==copy_stream:
                chain.append(e);break
            if e['stream_id']==record['stream_id']:return False
            skipped.append(e['source_event_id']);skipped_streams.append(e['stream_id']);next_id+=1
        copy,end=chain[-2:]
        if copy['stream_id'] in skipped_streams:return False
        if not (all(e['stream_id']==copy['stream_id'] for e in chain) and copy['stream_id']!=record['stream_id']):return False
        if not (producer['end_ns']<=record['start_ns'] and record['end_ns']<=copy['start_ns'] and copy['end_ns']<=end['start_ns']):return False
        if has_wait and not record['end_ns']<=chain[0]['end_ns']<=copy['start_ns']:return False
        return put(c,[record,*chain],'sampling_output',role,
                   'reviewed sampling/output source; producer + ordered cross-stream RECORD/'+('WAIT/' if has_wait else '')+'COPY/RECORD task IDs; interleaved unrelated control records='+str(skipped)+'; transfer direction not inferred')

    for c in model['cycles']:
        if not c.get('draft'):continue
        key=c['clock_id'],c['draft_stream'];rows=streams[key];ts=starts[key]
        status=dict(cycle_id=c['cycle_id'],input=False,prepare=False,tail=False,target_output_copy=False,draft_output_copy=False)
        # A complete input program immediately preceding this graph activation.
        stop=bisect.bisect_left(ts,c['anchor_ns'])
        count=len(program['input_names']);prefix=rows[max(0,stop-count):stop]
        if names(prefix)==program['input_names']:
            status['input']=put(c,prefix,'input_prepare','target',
                'reviewed runner input/attention metadata program; complete ordered copy/index/slot-mapping/metadata sequence before unique Target graph activation')
        # Complete inter-model program, including sampled-result processing.
        lo=bisect.bisect_left(ts,c['target']['end_ns']);hi=bisect.bisect_left(ts,c['draft']['start_ns'])
        prepare=rows[lo:hi];kv=program['context_kv_names'];n=spec['draft_layers']
        expected=program['prepare_names']+kv*n+program['prepare_suffix']
        valid=names(prepare)==expected and vocab(prepare[1],spec['hidden_size'])
        if valid:
            fusion=prepare[39:43];ins=signature(fusion[0],'Input Shapes');out=signature(fusion[-1],'Output Shapes')
            valid=len(ins)==3 and len(set(ins))==1 and bool(ins[0]) and ins[0][-1]==spec['hidden_size'] and bool(out) and out[0]==ins[0]
            for layer in range(n):
                block=prepare[len(program['prepare_names'])+layer*len(kv):len(program['prepare_names'])+(layer+1)*len(kv)]
                inp=signature(block[1],'Input Shapes');projected=signature(block[1],'Output Shapes')
                valid &= len(inp)>=2 and bool(projected) and inp[0]==out[0] and inp[1][-1:]==(spec['hidden_size'],) and projected[0][-1:]==inp[1][:1]
        if valid:
            for section in program['prepare_sections']:
                put(c,prepare[section['start']:section['end']],section['stage'],section['role'],
                    'complete reviewed inter-model program + tensor signatures; '+section['source'])
            base=len(program['prepare_names'])
            for layer in range(n):
                put(c,prepare[base+layer*len(kv):base+(layer+1)*len(kv)],'draft_context_kv','draft',
                    'precompute_and_store_context_kv: complete per-layer projection/norm/RoPE/cache-store program + matching context tensor shapes',layer)
            put(c,prepare[base+n*len(kv):],'input_prepare','draft','input_ids cast immediately before verified Draft Embedding in complete reviewed program')
            status['prepare']=True
            status['target_output_copy']=output_copy(c,prepare[32],'target')
        # Full logits + repeated Markov/selection program. Repetition is observed,
        # never equated with a configured speculative-token count.
        begin=bisect.bisect_left(ts,c['draft']['end_ns']);p=program['tail_prefix'];motif=program['markov_names']
        tail=rows[begin:begin+len(p)]
        if names(tail)==p and vocab(tail[2],spec['hidden_size']):
            pos=begin+len(p);blocks=[]
            while names(rows[pos:pos+len(motif)])==motif:
                block=rows[pos:pos+len(motif)]
                emb=signature(block[1],'Input Shapes')
                if not emb or emb[0]!=(spec['vocab_size'],spec['markov_rank']) or not vocab(block[2],spec['markov_rank']):break
                blocks.append(block);pos+=len(motif)
            if blocks:
                put(c,tail,'draft_logits','draft','complete output selection/norm/full-vocabulary projection/copy sequence')
                for block in blocks:
                    put(c,block[:6],'draft_markov','draft','complete Markov embedding/projection/logit-add program with vocabulary/rank signature checks')
                    put(c,block[6:],'sampling_verify','draft','complete Markov greedy-selection slice/ArgMax/cast/output-copy program')
                status.update(tail=True,markov_steps_observed=len(blocks))
                status['draft_output_copy']=output_copy(c,blocks[-1][-1],'draft')
        for field in ('input','prepare','tail','target_output_copy','draft_output_copy'):
            if not status[field]:c['issues'].append(dict(reason='extended_stage_program_unmatched',program=field))
        audit.append(status)
    model['stage_program_validation']=dict(program_id=program['id'],cycles=audit,
        all_programs_matched=bool(audit) and all(all(c[k] for k in ('input','prepare','tail','target_output_copy','draft_output_copy')) for c in audit))
    return model
