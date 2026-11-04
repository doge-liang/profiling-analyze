"""Versioned structural adapter. Device cycles are not CPU Steps or requests."""
from collections import Counter, defaultdict
import ast
import json
from pathlib import Path
from .supplementary import file_info

ADAPTER = 'deepseek_v4_dspark_device_v1'
REVIEWED_CONTRACT = Path(__file__).resolve().parents[1]/'configs/runtime-dspark-reviewed.json'
LAYER = ['HcPre','KvQuantSparseAttnSharedkv','HcPost','HcPre',
         'MoeDistributeDispatchV3','MoeDistributeCombineV3','HcPost']
HEAD = ['aclnnInplaceCopy_CastAiCore_Cast','aclnnPowTensorScalar_SquareAiCore_Square',
        'aclnnMean_ReduceMeanAiCore_ReduceMean','aclnnAdds_AddAiCore_Add','aclnnRsqrt_RsqrtAiCore_Rsqrt',
        'aclnnMatmul_MatMulV3Common_MatMulV3','aclnnMul_MulAiCore_Mul','aclnnMul_MulAiCore_Mul',
        'aclnnAdd_AddAiCore_Add','aclnnSigmoid_SigmoidAiCore_Sigmoid','aclnnAdds_AddAiCore_Add',
        'aclnnMul_MulAiCore_Mul','aclnnReduceSum_ReduceSumOpAiCore_ReduceSum','aclnnInplaceCopy_CastAiCore_Cast']
EMBED = 'aclnnEmbedding_GatherV2AiCore_GatherV2'
REPEAT = 'aclnnRepeat_TileAiCore_Tile'
MATMUL = 'aclnnMatmul_MatMulV3Common_MatMulV3'
SENTINELS = ('4294967295','-1')


def contract(conditions, root):
    target = conditions.get('models',{}).get('target',{})
    spec = conditions.get('speculation',{})
    execution = conditions.get('execution',{})
    if target.get('model_type') != 'deepseek_v4' or spec.get('method') != 'dspark' or spec.get('enabled') is not True:
        raise ValueError('This adapter requires confirmed DeepSeek V4 + DSpark; other methods need their own adapter')
    if execution.get('target_mode') != 'graph' or execution.get('draft_mode') != 'eager':
        raise ValueError('This adapter requires Target graph and Draft eager execution')
    if conditions.get('deployment',{}).get('tp') != 1 or conditions.get('deployment',{}).get('pp') not in (None,1):
        raise ValueError('This adapter supports TP=1 and a full local model; PP partition adapters are not implemented')
    layers, draft = target.get('num_hidden_layers'), spec.get('draft_layers')
    if any(type(n) is not int or n <= 0 for n in (layers,draft)):
        raise ValueError('Explicit positive Target/Draft layer counts required')
    if len(target.get('compress_ratios',[])) < layers:
        raise ValueError('Target compression sequence does not cover its layers')
    root = Path(root).resolve()
    paths = {
        'target': root/'vllm-ascend/vllm_ascend/models/deepseek_v4/model.py',
        'draft': root/'vllm-ascend/vllm_ascend/models/deepseek_v4/dspark.py',
        'proposer': root/'vllm-ascend/vllm_ascend/spec_decode/llm_base_proposer.py'}
    required = {'target': ('DeepseekV4Model','hc_pre','hc_post','hc_head','forward','compute_logits'),
                'draft': ('DeepseekV4DSparkModel','_get_dspark_num_mtp_layers','hc_head','forward','markov_bias'),
                'proposer': ('_run_merged_draft',)}
    sources={}
    reviewed_document=json.loads(REVIEWED_CONTRACT.read_text(encoding='utf-8-sig'))
    reviewed=reviewed_document['files']
    for key,path in paths.items():
        text=path.read_text(encoding='utf-8-sig')
        tree=ast.parse(text)
        symbols={n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        if not set(required[key]) <= symbols:
            raise ValueError('Unsupported source structure: '+key)
        sources[key]=file_info(path)
        reviewed_key={'target':'layer','draft':'dspark','proposer':'proposer'}[key]
        if sources[key]['sha256']!=reviewed[reviewed_key]['sha256']:
            raise ValueError('Unreviewed source revision for device adapter: '+key)
    # These are necessary source contracts; operator sequence checks remain mandatory.
    target_text=paths['target'].read_text(encoding='utf-8-sig')
    draft_text=paths['draft'].read_text(encoding='utf-8-sig')
    proposer_text=paths['proposer'].read_text(encoding='utf-8-sig')
    if not all(t in target_text for t in ('self.hc_head(', 'self.norm(hidden_states)', 'config.num_hidden_layers')):
        raise ValueError('Target forward source contract changed')
    if not all(t in draft_text for t in ('self.embed_tokens(input_ids)', 'for layer in self.layers.values()', 'self.norm(hidden_states)')):
        raise ValueError('Draft source contract changed')
    if not all(t in proposer_text for t in ('self.model.markov_embed(', 'self.model.markov_bias(', '.argmax(dim=-1)')):
        raise ValueError('DSpark sampling source contract changed')
    from .device_stages import stage_contract
    stage_program,stage_sources=stage_contract(reviewed_document,root,REVIEWED_CONTRACT)
    sources.update(stage_sources)
    return dict(adapter=ADAPTER,target_layers=layers,draft_layers=draft,stage_program_source=stage_program,
                hidden_size=target['hidden_size'],vocab_size=target['vocab_size'],
                markov_rank=target['dspark_markov_rank'],compress_ratios=target['compress_ratios'][:layers],
                sources=sources,deployed_revision_verified=False,
                evidence='caller-selected source + configuration + per-instance operator constraints; structural inference, not explicit runtime identity')


def shapes(raw):
    try:
        return [tuple(int(n) for n in part.split(',') if n.strip()) for part in str(raw).strip('"').split(';')]
    except ValueError:
        return []


def graph_instances(events):
    keys=defaultdict(lambda:defaultdict(list))
    for e in events:
        args=e['raw']['args']
        if str(args.get('Model Id')) not in SENTINELS and args.get('Model Id') is not None and 'connection_id' in args:
            keys[(e['clock_id'],str(args['Model Id']),str(args['connection_id']))][e['stream_id']].append(e)
    instances=[];issues=[]
    for key,streams in sorted(keys.items()):
        split={};valid=True
        for stream,rows in streams.items():
            rows.sort(key=lambda e:(e['start_ns'],e['source_index']))
            first=rows[0]['raw']['args'].get('Task Id')
            chunks=[[]]
            for e in rows:
                if chunks[-1] and first is not None and e['raw']['args'].get('Task Id')==first:
                    chunks.append([])
                chunks[-1].append(e)
            signatures=[[(e['raw']['args'].get('Task Id'),e['name']) for e in chunk] for chunk in chunks]
            valid &= all(s==signatures[0] for s in signatures)
            split[stream]=chunks
        counts={len(c) for c in split.values()}
        if not valid or len(counts)!=1:
            issues.append(dict(reason='graph_sequence_truncated_or_inconsistent',key=key,event_count=sum(len(r) for r in streams.values())))
            continue
        for i in range(next(iter(counts))):
            members=[e for chunks in split.values() for e in chunks[i]]
            instances.append(dict(key=key,members=members,start_ns=min(e['start_ns'] for e in members),
                                  end_ns=max(e['end_ns'] for e in members),has_layers=any(e['name']=='HcPre' for e in members)))
    return instances,issues


def parse_forward(kernels, expected_layers, main):
    """Single-stream complete layer grammar and entry/head match; never count-only."""
    rows=sorted(kernels,key=lambda k:(k['start_ns'],k['csv_line']))
    marked=[(i,k) for i,k in enumerate(rows) if k['name'] in set(LAYER)]
    if [k['name'] for _,k in marked] != LAYER*expected_layers:
        return None
    first=marked[0][0];last=marked[-1][0]
    if first<2 or [k['name'] for k in rows[first-2:first]] != [EMBED,REPEAT]:
        return None
    tail=[]
    for i in range(last+1,min(last+8,len(rows)-len(HEAD)+1)):
        if [k['name'] for k in rows[i:i+len(HEAD)]]==HEAD:
            finish=i+len(HEAD)-1
            if main:
                if finish+1>=len(rows) or rows[finish+1]['name']!='RmsNorm':
                    continue
                finish+=1
            tail.append(finish)
    if len(tail)!=1:
        return None
    layer_rows=[]
    for layer in range(expected_layers):
        marks=marked[layer*len(LAYER):(layer+1)*len(LAYER)]
        layer_rows.append(dict(layer=layer,start_ns=marks[0][1]['start_ns'],end_ns=marks[-1][1]['end_ns'],
            attention=(marks[0][0],marks[2][0]),moe=(marks[3][0],marks[6][0])))
    return dict(rows=rows[first-2:tail[0]+1],all_rows=rows,layer_rows=layer_rows,
                start_ns=rows[first-2]['start_ns'],end_ns=rows[tail[0]]['end_ns'])


def reconstruct(events, kernels, spec, rank):
    instances,issues=graph_instances(events)
    event_by_id={e['source_event_id']:e for e in events}
    kernel_by_id={k['source_event_id']:k for k in kernels if k['source_event_id']}
    streams=defaultdict(list)
    for k in kernels:
        if k['source_event_id']:
            streams[(k['clock_id'],k['stream_id'])].append(k)
    for rows in streams.values():
        rows.sort(key=lambda k:(k['start_ns'],k['csv_line']))
    activations=sorted([e for e in events if e['name']=='MODEL_EXECUTE'],key=lambda e:e['start_ns'])
    cycles=[]
    for graph in sorted((g for g in instances if g['has_layers']),key=lambda g:g['start_ns']):
        primary=defaultdict(list)
        for e in graph['members']:
            if e['source_event_id'] in kernel_by_id:
                primary[e['stream_id']].append(kernel_by_id[e['source_event_id']])
        parsed=[(stream,p) for stream,rows in primary.items() if (p:=parse_forward(rows,spec['target_layers'],True))]
        launches=[e for e in activations if e['clock_id']==graph['key'][0] and e['start_ns']<=graph['start_ns']<e['end_ns']]
        if len(parsed)!=1 or len(launches)!=1:
            issues.append(dict(reason='target_grammar_or_activation_not_unique',graph_key=graph['key'],start_ns=graph['start_ns']))
            continue
        stream,forward=parsed[0];launch=launches[0]
        later=[e['start_ns'] for e in activations if e['clock_id']==launch['clock_id'] and e['start_ns']>launch['start_ns']]
        next_launch=min(later) if later else None
        groups=[g for g in instances if g['key'][:2]==graph['key'][:2] and g['start_ns']>=launch['start_ns'] and (next_launch is None or g['end_ns']<=next_launch)]
        counts=Counter(g['key'] for g in groups)
        members=[e for g in groups if counts[g['key']]==1 for e in g['members']]
        cycle=dict(cycle_id=f'{rank}:device-cycle:{len(cycles):03d}',ordinal=len(cycles),clock_id=launch['clock_id'],
                   anchor_event_id=launch['source_event_id'],anchor_ns=launch['start_ns'],next_anchor_ns=next_launch,
                   target_stream=stream,target=forward,draft=None,members={},issues=[],
                   quality='source_and_device_structure_inferred',complete_request=False,host_step_id=None)
        def assign(rows,stage,role,reason,layer=None):
            for row in rows:
                eid=row['source_event_id']
                old=cycle['members'].get(eid)
                if old and old['stage']!=stage:
                    cycle['issues'].append(dict(reason='conflicting_stage',event_id=eid))
                    continue
                cycle['members'][eid]=dict(stage=stage,role=role,evidence=reason,layer=layer)
        assign(members,'target_graph_aux','target','same-model unique graph activation and equal stream task sequences')
        # More specific stages replace the graph envelope classification.
        for k in forward['rows']:
            cycle['members'].pop(k['source_event_id'],None)
        assign(forward['rows'],'target_forward','target','entry + complete layer grammar + hc_head + final norm')
        for layer_row in forward['layer_rows']:
            for k in forward['rows']:
                if layer_row['start_ns']<=k['start_ns'] and k['end_ns']<=layer_row['end_ns']:
                    cycle['members'][k['source_event_id']]['layer']=layer_row['layer']
        # A unique complete eager block is matched structurally between graph activations.
        # Windows locate candidates only; members are whole stream-sequence objects.
        draft_candidates=[]
        for (clock,dstream),rows in streams.items():
            if clock!=cycle['clock_id']:
                continue
            candidates=[k for k in rows if k['model_id'] in SENTINELS and k['start_ns']>=forward['end_ns']
                        and (next_launch is None or k['end_ns']<=next_launch)]
            p=parse_forward(candidates,spec['draft_layers'],False)
            if p:
                draft_candidates.append((dstream,p,candidates))
        if len(draft_candidates)==1:
            dstream,draft,dynamic=draft_candidates[0]
            cycle.update(draft=draft,draft_stream=dstream)
            assign(draft['rows'],'draft_forward','draft','unique complete eager entry/layer/head sequence after target')
            for layer_row in draft['layer_rows']:
                for k in draft['rows']:
                    if layer_row['start_ns']<=k['start_ns'] and k['end_ns']<=layer_row['end_ns']:
                        cycle['members'][k['source_event_id']]['layer']=layer_row['layer']
            # Versioned multi-stream motifs: infer only complete repeated auxiliary
            # programs with the same token extent, not arbitrary temporal overlap.
            output_shape=shapes(draft['rows'][0]['raw'].get('Output Shapes',''))
            token_extent=output_shape[0][0] if output_shape and output_shape[0] else None
            motifs=[['DynamicMxQuant','aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3',
                     'RmsNorm','InplacePartialRotaryMul','KvCompressEpilog'],
                    ['DynamicMxQuant','aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3',
                     'SwigluGroupQuant','aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3']]
            for (clock,aux_stream),rows in streams.items():
                if clock!=cycle['clock_id'] or aux_stream==dstream:
                    continue
                aux=[k for k in rows if k['model_id'] in SENTINELS and k['start_ns']>=draft['start_ns']
                     and (next_launch is None or k['end_ns']<=next_launch)]
                for motif in motifs:
                    if [k['name'] for k in aux]!=motif*spec['draft_layers']:
                        continue
                    extents=[shapes(k['raw'].get('Input Shapes','')) for k in aux[::len(motif)]]
                    if token_extent is None or not all(s and s[0] and s[0][0]==token_extent for s in extents):
                        continue
                    for layer in range(spec['draft_layers']):
                        assign(aux[layer*len(motif):(layer+1)*len(motif)],'draft_auxiliary','draft',
                               'complete per-layer auxiliary motif + matching token extent + unique eager block; structural inference',layer)
            # The confirmed TP=1 source emits full-vocabulary projections separately.
            def vocab(k,hidden):
                s=shapes(k['raw'].get('Input Shapes',''));o=shapes(k['raw'].get('Output Shapes',''))
                return k['name']==MATMUL and len(s)>=2 and s[1]==(spec['vocab_size'],hidden) and bool(o) and len(o[0])==2 and o[0][-1]==spec['vocab_size']
            target_logits=[k for k in dynamic if k['end_ns']<=draft['start_ns'] and vocab(k,spec['hidden_size'])]
            draft_logits=[k for k in dynamic if k['start_ns']>=draft['end_ns'] and vocab(k,spec['hidden_size'])]
            if len(target_logits)==1:
                assign(target_logits,'target_logits','target','unique full-vocab projection between complete target and draft blocks')
            if len(draft_logits)==1:
                assign(draft_logits,'draft_logits','draft','unique full-vocab projection after draft hc_head')
                pos=dynamic.index(draft_logits[0])
                if pos and dynamic[pos-1]['name']=='RmsNorm':
                    assign([dynamic[pos-1]],'draft_logits','draft','norm immediately before full-vocab projection')
                tail=dynamic[pos+1:]
                markov=[i for i,k in enumerate(tail) if k['name']==EMBED and shapes(k['raw'].get('Input Shapes',''))[:1]==[(spec['vocab_size'],spec['markov_rank'])]]
                for j,i in enumerate(markov):
                    block=tail[i:markov[j+1] if j+1<len(markov) else len(tail)]
                    projections=[k for k in block if vocab(k,spec['markov_rank'])]
                    choices=[k for k in block if k['name']=='aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2'
                             and shapes(k['raw'].get('Input Shapes','')) and shapes(k['raw']['Input Shapes'])[0][-1:]==(spec['vocab_size'],)]
                    if len(projections)==len(choices)==1 and projections[0]['start_ns']<choices[0]['start_ns']:
                        assign([block[0],projections[0]],'draft_markov','draft','Markov embedding/projection signatures and following greedy selection')
                        assign(choices,'sampling_verify','draft','greedy ArgMax following unique Markov projection')
                        for k in block[block.index(choices[0])+1:block.index(choices[0])+2]:
                            if k['name']=='aclnnArgMax_CastAiCore_Cast':
                                assign([k],'sampling_verify','draft','ArgMax output cast')
            # Target argmax only when bounded by its own unique logits and Draft entry.
            if len(target_logits)==1:
                choices=[k for k in dynamic if k['start_ns']>=target_logits[0]['end_ns'] and k['end_ns']<=draft['start_ns']
                         and k['name']=='aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2'
                         and shapes(k['raw'].get('Input Shapes','')) and shapes(k['raw']['Input Shapes'])[0][-1:]==(spec['vocab_size'],)]
                assign(choices,'sampling_verify','target','ArgMax after Target full-vocab logits before Draft entry; subset only')
        else:
            cycle['issues'].append(dict(reason='draft_grammar_not_unique',candidate_count=len(draft_candidates)))
        # Specific metadata op is preparatory; no blanket assignment of arbitrary copies.
        previous=max([e['start_ns'] for e in activations if e['clock_id']==launch['clock_id'] and e['start_ns']<launch['start_ns']],default=-1)
        metadata=[k for k in kernels if k['clock_id']==launch['clock_id'] and previous<k['start_ns']<launch['start_ns']
                  and k['name']=='aclnnVllmQuantLightningIndexerMetadata_VllmQuantLightningIndexerMetadata_VllmQuantLightningIndexerMetadata']
        if len(metadata)==1:
            assign(metadata,'input_prepare','target','unique indexer metadata kernel before graph activation; subset only')
        cycle['target_graph_member_count']=len(members)
        cycles.append(cycle)
    ownership=defaultdict(list)
    for cycle in cycles:
        for eid in cycle['members']:
            ownership[eid].append(cycle['cycle_id'])
    for cycle in cycles:
        for eid in list(cycle['members']):
            if len(ownership[eid])!=1:
                cycle['members'].pop(eid)
                cycle['issues'].append(dict(reason='shared_across_device_cycles',event_id=eid))
        # Reduce parsed objects; member IDs remain the canonical device evidence.
        for role in ('target','draft'):
            parsed=cycle.get(role)
            if parsed:
                cycle[role]=dict(start_ns=parsed['start_ns'],end_ns=parsed['end_ns'],
                    entry_event_id=parsed['rows'][0]['source_event_id'],end_event_id=parsed['rows'][-1]['source_event_id'],
                    layers=[dict(layer=x['layer'],start_ns=x['start_ns'],end_ns=x['end_ns']) for x in parsed['layer_rows']])
    from .device_stages import extend_stages
    return extend_stages(events,kernels,dict(adapter=spec,cycles=cycles,issues=issues,
                policy='Rank-local structurally reconstructed cycles; no CPU Step, request identity or cross-rank alignment invented'))
