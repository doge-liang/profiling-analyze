import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
from profiling_analyze.device_model import LAYER,HEAD,EMBED,REPEAT,ADAPTER,contract,parse_forward,graph_instances
from profiling_analyze.__main__ import main
from tests.support import scratch_directory


def fixture(root):
    runtime=root/'runtime';base=runtime/'vllm-ascend/vllm_ascend'
    bodies={
        'models/deepseek_v4/model.py':'''class DeepseekV4Model:
 def hc_pre(self): pass
 def hc_post(self): pass
 def hc_head(self): pass
 def compute_logits(self): pass
 def forward(self,config,hidden_states):
  n=config.num_hidden_layers
  self.hc_head()
  return self.norm(hidden_states)
''',
        'models/deepseek_v4/dspark.py':'''def _get_dspark_num_mtp_layers(config): return 1
class DeepseekV4DSparkModel:
 def hc_head(self): pass
 def markov_bias(self): pass
 def forward(self,input_ids,hidden_states):
  self.embed_tokens(input_ids)
  for layer in self.layers.values(): pass
  return self.norm(hidden_states)
''',
        'spec_decode/llm_base_proposer.py':'''def _run_merged_draft(self,x):
 self.model.markov_embed(x)
 self.model.markov_bias(x)
 return x.argmax(dim=-1)
'''}
    reviewed={'files':{}}
    for key,(name,text) in zip(('layer','dspark','proposer'),bodies.items()):
        path=base/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
        reviewed['files'][key]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    reviewed_path=root/'reviewed.json';reviewed_path.write_text(json.dumps(reviewed))
    condition=dict(schema_version=1,models={'target':dict(model_type='deepseek_v4',num_hidden_layers=2,compress_ratios=[128,4],hidden_size=16,vocab_size=128,dspark_markov_rank=4)},
        speculation=dict(method='dspark',enabled=True,draft_layers=1),execution=dict(target_mode='graph',draft_mode='eager'),deployment=dict(tp=1,dp=16,ep=16,pp=None))
    cp=root/'conditions.json';cp.write_text(json.dumps(condition))
    profile=root/'capture'/'ASCEND_PROFILER_OUTPUT';profile.mkdir(parents=True)
    (profile.parent/'profiler_info_8.json').write_text('{"rank_id":8}')
    db=sqlite3.connect(profile/'ascend_pytorch_profiler_8.db')
    db.execute('CREATE TABLE RANK_DEVICE_MAP(rankId INTEGER,deviceId INTEGER)');db.execute('INSERT INTO RANK_DEVICE_MAP VALUES(8,0)');db.commit();db.close()
    events=[];kernels=[];tasks=[]
    def add(name,t,task,stream,model,connection,kind='AI_CORE'):
        events.append(dict(ph='X',name=name,pid=9,tid=stream,ts=t,dur=1,args={'Physic Stream Id':stream,'Task Id':task,'Model Id':model,'connection_id':connection,'Task Type':kind}))
        tasks.append([0,kind,stream,task,t,t+1])
        if kind=='MODEL_EXECUTE':return
        shape='"128,16;8;1"' if name==EMBED else '"8,16"'
        kernels.append(dict(Name=name,**{'Stream ID':stream,'Task ID':task,'Model ID':model,'Start Time(us)':t,'Duration(us)':1,
            'Input Shapes':shape,'Input Data Types':'BFLOAT16','Input Formats':'ND','Output Shapes':'"8,16"','Output Data Types':'BFLOAT16','Output Formats':'ND'}))
    target=[EMBED,REPEAT]+LAYER*2+HEAD+['RmsNorm']
    draft=[EMBED,REPEAT]+LAYER+HEAD
    for cycle in range(3):
        offset=cycle*1000
        add('MODEL_EXECUTE',offset,cycle,7,4294967295,100+cycle,'MODEL_EXECUTE')
        # The first task starts inside activation. Later graph tasks run asynchronously.
        for i,name in enumerate(target):add(name,offset+i*2+0.5,i+1,3,6,44)
        for i,name in enumerate(draft):add(name,offset+100+i*2,1000+cycle*100+i,7,4294967295,2000+cycle*100+i)
    (profile/'trace_view.json').write_text(json.dumps(events))
    with (profile/'kernel_details.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(kernels[0]));w.writeheader();w.writerows(kernels)
    with (profile/'task_time.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['Device_id','kernel_type','stream_id','task_id','task_start(us)','task_stop(us)']);w.writerows(tasks)
    manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(schema_version=1,adapter=ADAPTER,test_conditions=str(cp),source_root=str(runtime),ranks=[dict(rank_id=8,profile=str(profile))])))
    return manifest,reviewed_path,condition,runtime


class DeviceReportTests(unittest.TestCase):
    def test_device_cli_without_host_retains_local_cycles_and_reproduces(self):
        with scratch_directory() as folder:
            root=Path(folder);manifest,reviewed,_,_=fixture(root)
            with patch('profiling_analyze.device_model.REVIEWED_CONTRACT',reviewed):
                for name in ('one','two'):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(main(['device-report','--manifest',str(manifest),'--output',str(root/name)]),0)
            data=json.loads((root/'one/report_data.json').read_text(encoding='utf-8'))
            rank=data['ranks'][0]
            self.assertEqual(rank['stats']['cycle_count'],3)
            self.assertEqual(rank['stats']['default_cycle_count'],2)
            self.assertEqual(rank['device_identity']['device_id'],0)
            self.assertTrue(rank['validation']['task_coverage'])
            self.assertFalse(data['validation']['cross_rank_alignment'])
            self.assertIsNone(rank['stats']['resources']['mfu'])
            self.assertTrue(all(c['complete_request'] is False for c in rank['stats']['cycles']))
            files=lambda p:{str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file()}
            self.assertEqual(files(root/'one'),files(root/'two'))

    def test_wrong_model_mode_and_source_revision_are_rejected(self):
        with scratch_directory() as folder:
            _,reviewed,config,runtime=fixture(Path(folder))
            with patch('profiling_analyze.device_model.REVIEWED_CONTRACT',reviewed):
                bad=copy.deepcopy(config);bad['speculation']['method']='new_method'
                with self.assertRaisesRegex(ValueError,'confirmed'):contract(bad,runtime)
                bad=copy.deepcopy(config);bad['execution']['draft_mode']='graph'
                with self.assertRaisesRegex(ValueError,'eager'):contract(bad,runtime)
                path=runtime/'vllm-ascend/vllm_ascend/models/deepseek_v4/dspark.py'
                path.write_text(path.read_text()+'\n# different source\n')
                with self.assertRaisesRegex(ValueError,'Unreviewed'):contract(config,runtime)

    def test_equal_counts_bad_order_or_missing_head_fail(self):
        names=[EMBED,REPEAT]+LAYER+HEAD
        rows=[dict(name=name,start_ns=i*2,end_ns=i*2+1,csv_line=i) for i,name in enumerate(names)]
        self.assertIsNotNone(parse_forward(rows,1,False))
        bad=copy.deepcopy(rows);bad[3]['name'],bad[6]['name']=bad[6]['name'],bad[3]['name']
        self.assertIsNone(parse_forward(bad,1,False))
        self.assertIsNone(parse_forward(rows[:-1],1,False))

    def test_truncated_auxiliary_graph_does_not_get_zipped(self):
        events=[]
        for stream,times in ((1,(0,10)),(2,(0,))):
            for t in times:
                events.append(dict(clock_id='c',stream_id=str(stream),source_index=len(events),start_ns=t,end_ns=t+1,name='x',raw={'args':{'Model Id':1,'connection_id':2,'Task Id':1}}))
        instances,issues=graph_instances(events)
        self.assertFalse(instances)
        self.assertEqual(issues[0]['reason'],'graph_sequence_truncated_or_inconsistent')
