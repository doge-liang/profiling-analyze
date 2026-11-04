import csv
import json
from pathlib import Path
import unittest
from tests.support import scratch_directory
from profiling_analyze.device_visual_data import build_rank_visual
from profiling_analyze.supplementary import SIGNATURES


class DeviceVisualDataTests(unittest.TestCase):
    def test_exact_times_role_denominators_zero_and_missing_pmu(self):
        with scratch_directory() as tmp:
            p=Path(tmp);origin=1793064212797107387
            signature=['1','FLOAT','ND','1','FLOAT','ND']
            op=dict(name='kernel',signature=signature,role='target')
            rank=dict(rank_id='8',input={'kernel_rows':4},stats=dict(active_event_count=4,top=[op],overview_top={'all':[op]},
                cycles=[dict(top_by_role={'all':[op]})]),layers=[])
            fields=['event_id','source_index','name','stream','start_ns','end_ns','cycle_id','role','stage','task_type','layer']
            with (p/'device_events.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for i,role in enumerate(('target','target','draft','')):
                    w.writerow(dict(event_id=f'8:event:{i}',source_index=i,name='kernel',stream=1,start_ns=origin+i*10,end_ns=origin+i*10+3,
                        cycle_id='8:device-cycle:001' if role else '',role=role,stage='forward',task_type='AI_CORE',layer='0'))
            with (p/'kernels.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['source_event_id','name','start_ns','end_ns','raw']);w.writeheader()
                for i,ratio in enumerate(('0','0.5','1','0.9')):
                    raw=dict(zip(SIGNATURES,signature));raw.update(aic_mac_ratio=ratio,aiv_vec_ratio='N/A')
                    w.writerow(dict(source_event_id=f'8:event:{i}',name='kernel',start_ns=origin+i*10,end_ns=origin+i*10+3,raw=json.dumps(raw)))
            first=build_rank_visual(p,rank)
            script=(p/'visual_data.js').read_text(encoding='utf-8')
            data=json.loads(script[len('window.registerDeviceVisual("8",'):-2])
            self.assertEqual(data['origin_ns'],str(origin))
            self.assertEqual(data['events'][1][:2],[10,3])
            self.assertEqual(data['kernel_totals']['8:device-cycle:001'],dict(all=9,target=6,draft=3))
            sample=data['pmu']['8:device-cycle:001']['target:0']
            self.assertEqual(sample[0],[0.5,2,0.0,0.5])
            self.assertEqual(sample[1],[0.0,0,None,None])
            self.assertEqual(first,build_rank_visual(p,rank))
            self.assertEqual(script,(p/'visual_data.js').read_text(encoding='utf-8'))
            self.assertEqual(first['sources'][0]['path'],'device_events.csv')
