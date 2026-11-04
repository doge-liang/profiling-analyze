import copy
import json
from pathlib import Path
import unittest
from profiling_analyze.device_stages import extend_stages,stage_contract
from profiling_analyze.supplementary import file_info
from profiling_analyze.device_overview import period_record
from profiling_analyze.device_report import summarize
from tests.support import scratch_directory


def fixture():
    path=Path(__file__).resolve().parents[1]/'configs/device-dspark-stages-v1.json'
    program=json.loads(path.read_text(encoding='utf-8'))
    events=[];kernels=[];clock='0:clock';tick=0
    def add(name,stream='7',kind='AI_CORE',raw=None):
        nonlocal tick
        tick+=20
        e=dict(source_event_id='e'+str(len(events)),source_index=len(events),name=name,stream_id=stream,
               clock_id=clock,start_ns=tick,end_ns=tick+4,raw={'args':{'Task Type':kind,'Task Id':10000+len(events)}})
        if name=='MEMCPY_ASYNC':e['raw']['args']['Task Type']='MEMCPY_ASYNC'
        events.append(e)
        if kind=='AI_CORE' and name!='MEMCPY_ASYNC':
            kernels.append(dict(source_event_id=e['source_event_id'],raw=raw or {}))
        return e
    prefix=[add(n) for n in program['input_names']]
    anchor=tick+5;target=add('target-body','3');target_end=target['end_ns']
    prep=[add(n) for n in program['prepare_names']+program['context_kv_names']+program['prepare_suffix']]
    def raw(e,ins,outs):
        next(k for k in kernels if k['source_event_id']==e['source_event_id'])['raw']={'Input Shapes':ins,'Output Shapes':outs}
    raw(prep[1],'8,16;128,16','8,128')
    raw(prep[39],'8,16;8,16;8,16','8,48');raw(prep[42],'8,16;16','8,16')
    raw(prep[187],'8,16;512,16','8,512')
    draft=add('draft-body');draft_end=draft['end_ns']
    tail=[add(n) for n in program['tail_prefix']+program['markov_names']*2]
    raw(tail[2],'8,16;128,16','8,128')
    for start in (4,14):
        raw(tail[start+1],'128,4;8','8,4');raw(tail[start+2],'8,4;128,4','8,128')
    # Insert an explicit producer -> record -> wait -> copy -> record chain.
    def chain(producer,tid):
        t=producer['end_ns'];result=[]
        for delta,name,stream,s,e in [(0,'DAVID_EVENT_RECORD','7',t+1,t+2),
                 (1,'DAVID_EVENT_WAIT',str(tid),t-10,t+3),(2,'MEMCPY_ASYNC',str(tid),t+4,t+6),
                 (3,'DAVID_EVENT_RECORD',str(tid),t+7,t+8)]:
            row=add(name,stream,kind=name)
            row.update(start_ns=s,end_ns=e);row['raw']['args']['Task Id']=tid+delta;result.append(row)
        return result
    chains=[chain(prep[32],1000),chain(tail[-1],2000)]
    c=dict(cycle_id='0:device-cycle:000',ordinal=0,clock_id=clock,anchor_ns=anchor,draft_stream='7',
           target={'start_ns':target['start_ns'],'end_ns':target_end},draft={'start_ns':draft['start_ns'],'end_ns':draft_end},
           members={target['source_event_id']:dict(stage='target_forward',role='target',layer=None),
                    draft['source_event_id']:dict(stage='draft_forward',role='draft',layer=None)},issues=[])
    model=dict(adapter=dict(stage_program_source=file_info(path),draft_layers=1,hidden_size=16,vocab_size=128,markov_rank=4),cycles=[c])
    return events,kernels,model,prep,chains


class DeviceStageTests(unittest.TestCase):
    def test_changed_preparation_source_is_rejected(self):
        with scratch_directory() as tmp:
            root=Path(tmp);runtime=root/'runtime';runtime.mkdir()
            source=runtime/'model.py';source.write_text('reviewed source',encoding='utf-8')
            program=root/'stages.json'
            program.write_text(json.dumps(dict(schema_version=1,id='deepseek_v4_dspark_stages_v1',files={'model.py':file_info(source)['sha256']})),encoding='utf-8')
            reviewed={'device_stage_program':'stages.json'}
            saved,sources=stage_contract(reviewed,runtime,root/'reviewed.json')
            self.assertEqual(saved['path'],str(program.resolve()))
            self.assertEqual(len(sources),1)
            source.write_text('changed source',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Unreviewed source revision'):
                stage_contract(reviewed,runtime,root/'reviewed.json')

    def test_complete_programs_classify_all_active_events_without_moving_forward(self):
        events,kernels,model,prep,chains=fixture();before=copy.deepcopy(model['cycles'][0]['draft'])
        result=extend_stages(events,kernels,model);c=result['cycles'][0]
        self.assertEqual(c['draft'],before)
        self.assertTrue(result['stage_program_validation']['all_programs_matched'])
        self.assertTrue(all(e['source_event_id'] in c['members'] for e in events))
        self.assertEqual(c['members'][prep[40]['source_event_id']]['stage'],'draft_feature_fusion')
        self.assertEqual(c['members'][prep[187]['source_event_id']]['stage'],'draft_context_kv')
        self.assertEqual(c['members'][prep[187]['source_event_id']]['context_layer'],0)
        self.assertEqual(c['members'][chains[0][2]['source_event_id']]['stage'],'sampling_output')

    def test_wrong_order_or_tensor_shape_is_not_assigned_by_time_window(self):
        for change in ('order','shape'):
            events,kernels,model,prep,_=fixture()
            if change=='order':prep[40]['name']='unrelated-kernel'
            else:
                k=next(k for k in kernels if k['source_event_id']==prep[187]['source_event_id'])
                k['raw']['Input Shapes']='8,99;512,16'
            result=extend_stages(events,kernels,model)
            self.assertFalse(result['stage_program_validation']['cycles'][0]['prepare'])
            self.assertNotIn(prep[40]['source_event_id'],result['cycles'][0]['members'])

    def test_nearby_copy_without_task_identity_is_not_assigned(self):
        events,kernels,model,_,chains=fixture()
        chains[1][2]['raw']['args']['Task Id']=999999
        result=extend_stages(events,kernels,model)
        self.assertFalse(result['stage_program_validation']['cycles'][0]['draft_output_copy'])
        self.assertNotIn(chains[1][2]['source_event_id'],result['cycles'][0]['members'])

    def test_export_without_wait_requires_record_copy_record_identity(self):
        events,kernels,model,_,chains=fixture()
        record,wait,copy_event,end=chains[1]
        events.remove(wait)
        copy_event['raw']['args']['Task Id']-=1;end['raw']['args']['Task Id']-=1
        result=extend_stages(events,kernels,model)
        self.assertTrue(result['stage_program_validation']['cycles'][0]['draft_output_copy'])
        self.assertIn('RECORD/COPY/RECORD',result['cycles'][0]['members'][copy_event['source_event_id']]['evidence'])

    def test_unrelated_control_record_can_interleave_but_active_work_cannot(self):
        for kind,expected in [('DAVID_EVENT_RECORD',True),('AI_CORE',False)]:
            events,kernels,model,_,chains=fixture()
            record,wait,copy_event,end=chains[0]
            extra=copy.deepcopy(wait);extra.update(source_event_id='unrelated',source_index=9999,name=kind,stream_id='other')
            extra['raw']['args'].update({'Task Id':1002,'Task Type':kind})
            copy_event['raw']['args']['Task Id']+=1;end['raw']['args']['Task Id']+=1;events.append(extra)
            result=extend_stages(events,kernels,model)
            self.assertEqual(result['stage_program_validation']['cycles'][0]['target_output_copy'],expected)
            self.assertNotIn('unrelated',result['cycles'][0]['members'])

    def test_unrelated_record_before_wait_keeps_copy_chain(self):
        events,kernels,model,_,chains=fixture()
        record,wait,copy_event,end=chains[0]
        extra=copy.deepcopy(record);extra.update(source_event_id='unrelated',source_index=9999,stream_id='other')
        extra['raw']['args']['Task Id']=1001
        for e in (wait,copy_event,end):e['raw']['args']['Task Id']+=1
        events.append(extra)
        result=extend_stages(events,kernels,model)
        self.assertTrue(result['stage_program_validation']['cycles'][0]['target_output_copy'])
        self.assertNotIn('unrelated',result['cycles'][0]['members'])

    def test_unrelated_record_after_copy_keeps_copy_chain(self):
        events,kernels,model,_,chains=fixture()
        record,wait,copy_event,end=chains[0]
        extra=copy.deepcopy(record);extra.update(source_event_id='unrelated',source_index=9999,stream_id='other')
        extra['raw']['args']['Task Id']=1003;end['raw']['args']['Task Id']+=1;events.append(extra)
        result=extend_stages(events,kernels,model)
        self.assertTrue(result['stage_program_validation']['cycles'][0]['target_output_copy'])
        self.assertNotIn('unrelated',result['cycles'][0]['members'])

    def test_new_draft_subphases_are_unioned_with_forward(self):
        c=dict(cycle_id='x',ordinal=0,first=True,start_ns='0',end_ns='100',span_ns=100,
               active_window_ns=100,free_ns=0,owned_active_ns=100,target=None,draft=None,
               phases=[dict(stage='draft_feature_fusion',intervals=[[0,20]]),
                       dict(stage='draft_context_kv',intervals=[[10,40]]),
                       dict(stage='draft_forward',intervals=[[30,90]]),
                       dict(stage='sampling_output',intervals=[[90,100]])])
        metrics=period_record('0',c)['metrics']
        self.assertEqual(metrics['draft'],90)
        self.assertEqual(metrics['draft_feature_fusion'],20)
        self.assertEqual(metrics['draft_context_kv'],30)
        self.assertEqual(metrics['sampling'],10)
        self.assertEqual(metrics['other'],0)

    def test_overlapping_other_cycle_keeps_owner_and_contributes_its_known_stage(self):
        def event(eid,a,b):
            return dict(source_event_id=eid,start_ns=a,end_ns=b,clock_id='clock',category='compute',raw={'args':{'Task Type':'AI_CORE'}})
        def cycle(eid,a,b,ordinal,stage,role):
            return dict(cycle_id=str(ordinal),ordinal=ordinal,quality='test',issues=[],target={'start_ns':a,'end_ns':b},draft=None,
                        members={eid:dict(stage=stage,role=role,layer=None)})
        events=[event('a',0,10),event('b',8,20)]
        model={'cycles':[cycle('a',0,10,0,'target_forward','target'),cycle('b',8,20,1,'input_prepare','draft')]}
        stats,owners,_=summarize(events,[],model,{'coverage_verified':True,'status':'verified'})
        self.assertEqual(owners['b']['cycle_id'],'1')
        first=stats['cycles'][0]
        self.assertFalse(any(p['stage']=='other_activity_in_window' for p in first['phases']))
        phase=next(p for p in first['phases'] if p['stage']=='input_prepare')
        self.assertEqual(phase['intervals'],[[8,10]])
        self.assertEqual(phase['owned_event_count'],0)
        self.assertEqual(phase['overlapping_cycle_events'][0]['cycle_id'],'1')
        self.assertEqual(period_record('0',first)['metrics']['input'],2)
        self.assertEqual(first['active_window_ns']+first['free_ns'],first['span_ns'])
