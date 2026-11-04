import copy
import json
import unittest
from pathlib import Path

from profiling_analyze.device_graph_model import (
    COMPILED_HEAD, LAYER, MARKOV, parse_graph_forward, reconstruct,
)
from profiling_analyze.device_model import HEAD, EMBED, REPEAT, MATMUL
from profiling_analyze.supplementary import file_info
from profiling_analyze.phase_analysis import ACTIVE_TASKS, CONTROL_TASKS
from tests.support import scratch_directory


class DeviceGraphModelTests(unittest.TestCase):
    def test_cann_92_control_waits_are_not_device_computation(self):
        labels={'EVENT RECORD','EVENT WAIT','NOTIFY RECORD','MODEL_WAIT_COMPLETE'}
        self.assertTrue(labels<=CONTROL_TASKS)
        self.assertFalse(labels & ACTIVE_TASKS)

    def spec(self):
        return dict(target_layers=2,draft_layers=1,hidden_size=16,vocab_size=128,
                    hc_mult=4,markov_rank=4,num_speculative_tokens=2)

    def rows(self,role):
        names=[EMBED,REPEAT]+LAYER*(2 if role=='target' else 1)
        names+=(COMPILED_HEAD+['RmsNorm']) if role=='target' else HEAD
        if role=='draft':
            names+=['aclnnIndex_IndexAiCore_Index','RmsNorm',MATMUL,'aclnnIndex_IndexAiCore_Index']+MARKOV*2
        rows=[]
        for i,name in enumerate(names):
            ins='8,16'
            if name==EMBED:ins='128,16;8;1'
            if name=='HcPre':ins='8,4,16'
            out='8,16'
            if role=='draft' and i>=len([EMBED,REPEAT]+LAYER+HEAD):
                if name==MATMUL:
                    ins='8,16;128,16' if i==len([EMBED,REPEAT]+LAYER+HEAD)+2 else '4,4;128,4'
                    out='4,128'
                if name==MARKOV[0]:ins='128,4;4'
            rows.append(dict(name=name,csv_line=i,source_event_id=str(i),start_ns=i*2,end_ns=i*2+1,
                raw={'Input Shapes':ins,'Output Shapes':out}))
        return rows

    def test_compiled_target_and_graph_draft_use_complete_order_and_shapes(self):
        for role in ('target','draft'):
            rows=self.rows(role)
            self.assertIsNotNone(parse_graph_forward(rows,self.spec(),role))
            bad=copy.deepcopy(rows)
            bad[3]['name'],bad[6]['name']=bad[6]['name'],bad[3]['name']
            self.assertIsNone(parse_graph_forward(bad,self.spec(),role))
            bad=copy.deepcopy(rows);bad[0]['raw']['Input Shapes']='128,8;8;1'
            self.assertIsNone(parse_graph_forward(bad,self.spec(),role))

    def fixture(self,folder,extra_launch=False):
        rule=Path(folder)/'rules.json'
        rule.write_text(json.dumps(dict(prepare_names=['uncollected'],target_input_names=['uncollected'])))
        spec=dict(self.spec(),stage_program_source=file_info(rule))
        events=[];kernels=[]
        for cycle in range(2):
            for role,model,stream,offset in [('target',59,'18',cycle*1000),('draft',53,'6',cycle*1000+400)]:
                events.append(dict(name='MODEL_EXECUTE',clock_id='clock',stream_id='61',source_index=len(events),
                    source_event_id=f'launch-{cycle}-{role}',start_ns=offset,end_ns=offset+2,
                    raw={'args':{'Model Id':model,'Task Id':10000+offset,'connection_id':offset}}))
                for i,k in enumerate(self.rows(role)):
                    k.update(source_event_id=f'{cycle}-{role}-{i}',stream_id=stream,clock_id='clock',model_id=str(model),
                             start_ns=k['start_ns']+offset+1,end_ns=k['end_ns']+offset+1)
                    kernels.append(k)
                    events.append(dict(name=k['name'],source_event_id=k['source_event_id'],source_index=len(events),
                        clock_id='clock',stream_id=stream,start_ns=k['start_ns'],end_ns=k['end_ns'],
                        raw={'args':{'Model Id':model,'Task Id':i,'connection_id':99}}))
        if extra_launch:
            events.append(dict(events[0],source_event_id='unrecognized-launch',start_ns=300,end_ns=302))
        return reconstruct(events,kernels,spec,'0')

    def test_two_graph_models_pair_only_after_independent_role_validation(self):
        with scratch_directory() as folder:
            model=self.fixture(folder)
        self.assertEqual(len(model['cycles']),2)
        self.assertTrue(all(c['draft'] for c in model['cycles']))
        ids=[eid for c in model['cycles'] for eid in c['members']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertTrue(all(c['host_step_id'] is None for c in model['cycles']))
        self.assertTrue(all(s['tail'] for s in model['stage_program_validation']['cycles']))

    def test_intervening_unrecognized_launch_does_not_get_ordinal_pairing(self):
        with scratch_directory() as folder:
            model=self.fixture(folder,extra_launch=True)
        self.assertIsNone(model['cycles'][0]['draft'])
        self.assertIsNotNone(model['cycles'][1]['draft'])


if __name__=='__main__':unittest.main()
