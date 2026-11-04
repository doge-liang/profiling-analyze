"""Conservative DSpark graph adapter with separate identities for each replay.

Graph role follows complete layer/entry/head grammar and tensor constraints.
Target/Draft pairing is a local structural inference supported by serialized
replay launches and the reviewed proposer; it is not request or CPU identity.
"""
import bisect
import json
from collections import Counter, defaultdict
from pathlib import Path

from .device_model import HEAD, EMBED, REPEAT, MATMUL, SENTINELS, graph_instances, shapes
from .supplementary import file_info

ADAPTER = 'deepseek_v4_dspark_graph_v2'
RULES = Path(__file__).resolve().parents[1] / 'configs/device-dspark-graph-v2.json'
ATTENTION = 'MixedQuantSparseFlashMla'
LAYER = ['HcPre', ATTENTION, 'HcPost', 'HcPre', 'MoeDistributeDispatchV3', 'MoeDistributeCombineV3', 'HcPost']
COMPILED_HEAD = ['aclnnInplaceCopy_CastAiCore_Cast', 'RmsNorm', MATMUL,
    'aclnnMul_MulAiCore_Mul', 'aclnnAdd_AddAiCore_Add', 'aclnnSigmoid_SigmoidAiCore_Sigmoid',
    'aclnnAdds_AddAiCore_Add', 'aclnnMul_MulAiCore_Mul',
    'aclnnReduceSum_ReduceSumOpAiCore_ReduceSum', 'aclnnInplaceCopy_CastAiCore_Cast']
MARKOV = ['aclnnEmbedding_EmbeddingAiCore_Embedding', MATMUL, 'aclnnAdd_AddAiCore_Add',
          'aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2', 'aclnnInplaceCopy_ViewCopyAiCore_ViewCopy']


def contract(conditions, root):
    target=conditions.get('models',{}).get('target',{})
    spec=conditions.get('speculation',{})
    execution=conditions.get('execution',{})
    if target.get('model_type')!='deepseek_v4' or spec.get('enabled') is not True or spec.get('method')!='dspark':
        raise ValueError('Graph adapter requires confirmed DeepSeek V4 + DSpark')
    if any(execution.get(k)!='graph' for k in ('target_mode','draft_mode')):
        raise ValueError('Graph adapter requires both Target and Draft graph execution')
    if conditions.get('deployment',{}).get('tp')!=1 or conditions.get('deployment',{}).get('pp')!=1:
        raise ValueError('Graph adapter requires TP=1, PP=1')
    layers,draft=target.get('num_hidden_layers'),spec.get('draft_layers')
    if any(type(x) is not int or x<=0 for x in (layers,draft,spec.get('num_speculative_tokens'))):
        raise ValueError('Explicit positive layer and speculative token counts required')
    if len(target.get('compress_ratios',[]))<layers:
        raise ValueError('Target compression sequence is incomplete')
    rules=json.loads(RULES.read_text(encoding='utf-8'))
    sources={}
    for relative,digest in rules['files'].items():
        source=file_info(Path(root)/relative)
        if source['sha256']!=digest:
            raise ValueError('Unreviewed graph runtime source: '+relative)
        sources[relative]=source
    return dict(adapter=ADAPTER,target_layers=layers,draft_layers=draft,
        hidden_size=target['hidden_size'],vocab_size=target['vocab_size'],
        hc_mult=target['hc_mult'],markov_rank=target['dspark_markov_rank'],
        num_speculative_tokens=spec['num_speculative_tokens'],
        compress_ratios=target['compress_ratios'][:layers],sources=sources,
        stage_program_source=file_info(RULES),deployed_revision_verified=False,
        evidence=rules['policy'],remaining=rules['gaps'])


def parse_graph_forward(kernels, spec, role):
    rows=sorted(kernels,key=lambda k:(k['start_ns'],k['csv_line']))
    count=spec['target_layers' if role=='target' else 'draft_layers']
    marks=[(i,k) for i,k in enumerate(rows) if k['name'] in set(LAYER)]
    if [k['name'] for _,k in marks]!=LAYER*count:return None
    first,last=marks[0][0],marks[-1][0]
    if first<2 or [k['name'] for k in rows[first-2:first]]!=[EMBED,REPEAT]:return None
    emb=rows[first-2];ins=shapes(emb['raw'].get('Input Shapes'));outs=shapes(emb['raw'].get('Output Shapes'))
    if len(ins)<2 or ins[0]!=(spec['vocab_size'],spec['hidden_size']) or len(ins[1])!=1:return None
    tokens=ins[1][0]
    if outs[:1]!=[(tokens,spec['hidden_size'])]:return None
    for i,k in marks:
        if k['name']=='HcPre' and shapes(k['raw'].get('Input Shapes'))[:1]!=[(tokens,spec['hc_mult'],spec['hidden_size'])]:return None
        if k['name']==ATTENTION:
            q=shapes(k['raw'].get('Input Shapes'))
            if not q or not q[0] or q[0][0]!=tokens:return None
    tails=[]
    for head in ([HEAD,COMPILED_HEAD] if role=='target' else [HEAD]):
        for pos in range(last+1,min(last+9,len(rows)-len(head)+1)):
            if [k['name'] for k in rows[pos:pos+len(head)]]!=head:continue
            end=pos+len(head)
            if role=='target':
                if end>=len(rows) or rows[end]['name']!='RmsNorm':continue
                end+=1
            if shapes(rows[end-1]['raw'].get('Output Shapes'))[:1]!=[(tokens,spec['hidden_size'])]:continue
            tails.append(end)
    if len(tails)!=1:return None
    layer_rows=[]
    for layer in range(count):
        block=marks[layer*7:(layer+1)*7]
        layer_rows.append(dict(layer=layer,start_ns=block[0][1]['start_ns'],end_ns=block[-1][1]['end_ns']))
    selected=rows[first-2:tails[0]]
    return dict(rows=selected,all_rows=rows,layer_rows=layer_rows,tokens=tokens,
        start_ns=selected[0]['start_ns'],end_ns=selected[-1]['end_ns'])


def reconstruct(events,kernels,spec,rank):
    rules=json.loads(Path(spec['stage_program_source']['path']).read_text(encoding='utf-8'))
    if file_info(spec['stage_program_source']['path'])!=spec['stage_program_source']:
        raise ValueError('Graph rules changed during analysis')
    graphs,issues=graph_instances(events)
    by_id={k['source_event_id']:k for k in kernels if k['source_event_id']}
    launches=sorted([e for e in events if e['name']=='MODEL_EXECUTE'],key=lambda e:e['start_ns'])
    replay=[]
    for graph in sorted((g for g in graphs if g['has_layers']),key=lambda g:g['start_ns']):
        streams=defaultdict(list)
        for e in graph['members']:
            if e['source_event_id'] in by_id:streams[e['stream_id']].append(by_id[e['source_event_id']])
        candidates=[(role,stream,p) for role in ('target','draft') for stream,ks in streams.items()
                    if (p:=parse_graph_forward(ks,spec,role))]
        anchors=[e for e in launches if e['clock_id']==graph['key'][0]
                 and str(e['raw']['args'].get('Model Id'))==graph['key'][1]
                 and e['start_ns']<=graph['start_ns']<e['end_ns']]
        if len(candidates)!=1 or len(anchors)!=1:
            issues.append(dict(reason='graph_role_or_activation_not_unique',graph_key=graph['key'],start_ns=graph['start_ns'],roles=len(candidates),activations=len(anchors)))
            continue
        role,stream,forward=candidates[0]
        replay.append(dict(role=role,stream=stream,forward=forward,graph=graph,launch=anchors[0]))
    cycles=[];audit=[];used=set()
    dynamic=defaultdict(list)
    for k in kernels:
        if k['model_id'] in SENTINELS and k['source_event_id']:dynamic[k['clock_id'],k['stream_id']].append(k)
    for rows in dynamic.values():rows.sort(key=lambda k:k['start_ns'])
    starts={key:[k['start_ns'] for k in rows] for key,rows in dynamic.items()}

    def vocab(k,hidden):
        s=shapes(k['raw'].get('Input Shapes'));o=shapes(k['raw'].get('Output Shapes'))
        return k['name']==MATMUL and len(s)>=2 and s[1]==(spec['vocab_size'],hidden) and bool(o) and o[0][-1:]==(spec['vocab_size'],)

    for index,target in enumerate(replay):
        if target['role']!='target':continue
        following=replay[index+1] if index+1<len(replay) else None
        launch=target['launch'];clock=launch['clock_id']
        next_launches=[e for e in launches if e['clock_id']==clock and e['stream_id']==launch['stream_id'] and e['start_ns']>launch['start_ns']]
        draft=following if (following and following['role']=='draft' and next_launches
            and following['launch']['source_event_id']==next_launches[0]['source_event_id']
            and target['graph']['end_ns']<=following['launch']['start_ns']) else None
        later_target=next((g for g in replay[index+1:] if g['role']=='target' and g['launch']['clock_id']==clock),None)
        next_anchor=later_target['launch']['start_ns'] if later_target else None
        c=dict(cycle_id=f'{rank}:device-cycle:{len(cycles):03d}',ordinal=len(cycles),clock_id=clock,
            anchor_event_id=launch['source_event_id'],anchor_ns=launch['start_ns'],next_anchor_ns=next_anchor,
            target_stream=target['stream'],draft_stream=draft['stream'] if draft else None,
            target=target['forward'],draft=draft['forward'] if draft else None,members={},issues=[],
            quality='source_and_graph_structure_inferred',complete_request=False,host_step_id=None,
            graph_pairing_evidence='unique complete role grammar + model-scoped activation + adjacent launches on same serialized stream + reviewed proposer order',
            target_graph_member_count=len(target['graph']['members']))
        status=dict(cycle_id=c['cycle_id'],target=True,draft=bool(draft),prepare=False,input=False,tail=False)
        def put(rows,stage,role,reason,layer=None):
            if any(r['source_event_id'] in used for r in rows):
                c['issues'].append(dict(reason='shared_graph_members',stage=stage));return False
            for r in rows:
                c['members'][r['source_event_id']]=dict(stage=stage,role=role,evidence=reason,layer=layer)
            return True
        for g in (target,draft):
            if not g:continue
            role=g['role'];forward=g['forward']
            put(g['graph']['members'],'target_graph_aux' if role=='target' else 'draft_auxiliary',role,'complete graph instance with unique role grammar; graph controls are excluded from activity')
            put(forward['rows'],role+'_forward',role,'entry signature + complete ordered layer grammar + head and output shape')
            for lr in forward['layer_rows']:
                for k in forward['rows']:
                    if lr['start_ns']<=k['start_ns'] and k['end_ns']<=lr['end_ns']:
                        c['members'][k['source_event_id']]['layer']=lr['layer']
            # Compiler-emitted scalar/input casts before embedding stay separate.
            prefix=[k for k in forward['all_rows'] if k['end_ns']<=forward['start_ns']]
            put(prefix,'input_prepare',role,'same graph prefix ending at verified token embedding')
        if not draft:c['issues'].append(dict(reason='draft_graph_pair_unavailable'))
        else:
            f=draft['forward'];tail=[k for k in f['all_rows'] if k['start_ns']>=f['end_ns']]
            # Indexed hidden states -> norm -> vocabulary logits -> seed gather,
            # then the captured, configured number of full Markov programs.
            prefix=['aclnnIndex_IndexAiCore_Index','RmsNorm',MATMUL,'aclnnIndex_IndexAiCore_Index']
            valid=([k['name'] for k in tail]==prefix+MARKOV*spec['num_speculative_tokens'])
            valid=valid and vocab(tail[2],spec['hidden_size'])
            if valid:
                for off in range(4,len(tail),len(MARKOV)):
                    block=tail[off:off+len(MARKOV)]
                    ins=shapes(block[0]['raw'].get('Input Shapes'))
                    valid &= bool(ins) and ins[0]==(spec['vocab_size'],spec['markov_rank']) and vocab(block[1],spec['markov_rank'])
            if valid:
                put(tail[:3],'draft_logits','draft','captured index/norm/full vocabulary projection')
                put(tail[3:4],'sampling_verify','draft','captured Markov seed index')
                for off in range(4,len(tail),len(MARKOV)):
                    put(tail[off:off+3],'draft_markov','draft','captured Markov embedding/bias/add with vocabulary and rank signature checks')
                    put(tail[off+3:off+5],'sampling_verify','draft','captured ArgMax and selected-token copy after Markov bias')
                status['tail']=True
            else:
                # Do not mislabel an unrecognized sampled tail as model compute.
                for k in tail:c['members'].pop(k['source_event_id'],None)
                c['issues'].append(dict(reason='draft_graph_tail_unmatched'))
            key=clock,launch['stream_id'];rows=dynamic.get(key,[]);ts=starts.get(key,[])
            lo=bisect.bisect_left(ts,target['forward']['end_ns']);hi=bisect.bisect_left(ts,draft['launch']['start_ns'])
            prepare=rows[lo:hi]
            if [k['name'] for k in prepare]==rules['prepare_names'] and vocab(prepare[6],spec['hidden_size']):
                fusion=prepare[16:20];ins=shapes(fusion[0]['raw'].get('Input Shapes'));out=shapes(fusion[-1]['raw'].get('Output Shapes'))
                valid=len(ins)==3 and len(set(ins))==1 and ins[0][-1:]==(spec['hidden_size'],) and out[:1]==ins[:1]
                valid &= rules['context_end']-rules['context_start']==spec['draft_layers']*rules['context_layer_size']
                for layer in range(spec['draft_layers']):
                    pos=rules['context_start']+layer*rules['context_layer_size']
                    projection=prepare[pos+1]
                    inp=shapes(projection['raw'].get('Input Shapes'));projected=shapes(projection['raw'].get('Output Shapes'))
                    valid &= len(inp)>=2 and inp[:1]==out[:1] and inp[1][-1:]==(spec['hidden_size'],) and bool(projected) and projected[0][-1:]==inp[1][:1]
                if valid:
                    for section in rules['prepare_sections']:
                        put(prepare[section['start']:section['end']],section['stage'],section['role'],'complete inter-model kernel program + signatures; '+section['source'])
                    for layer in range(spec['draft_layers']):
                        a=rules['context_start']+layer*rules['context_layer_size'];b=a+rules['context_layer_size']
                        block=prepare[a:b]
                        put(block,'draft_context_kv','draft','complete context projection/norm/rotary/cache-store sequence outside captured query graph')
                    status['prepare']=True
            if not status['prepare']:c['issues'].append(dict(reason='inter_model_program_unmatched',kernel_count=len(prepare)))
        key=clock,launch['stream_id'];rows=dynamic.get(key,[]);ts=starts.get(key,[])
        stop=bisect.bisect_left(ts,launch['start_ns']);n=len(rules['target_input_names']);prefix=rows[max(0,stop-n):stop]
        if [k['name'] for k in prefix]==rules['target_input_names']:
            status['input']=put(prefix,'input_prepare','target','complete input indexing/position/slot/attention metadata program preceding verified Target replay')
        used.update(c['members'])
        for role in ('target','draft'):
            f=c[role]
            if f:c[role]=dict(start_ns=f['start_ns'],end_ns=f['end_ns'],entry_event_id=f['rows'][0]['source_event_id'],end_event_id=f['rows'][-1]['source_event_id'],layers=f['layer_rows'],execution_token_positions=f['tokens'])
        cycles.append(c);audit.append(status)
    return dict(adapter=spec,cycles=cycles,issues=issues,
        stage_program_validation=dict(program_id=ADAPTER,cycles=audit,all_programs_matched=bool(audit) and all(all(c[k] for k in ('target','draft','input','prepare','tail')) for c in audit)),
        policy='Local structural cycles only; unmatched programs and activities are retained; no CPU, request or cross-rank identity inferred')
