import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from profiling_analyze import kv_evidence
from profiling_analyze.supplementary import file_info


class KVTests(unittest.TestCase):
    def test_optional_position_kept_and_source_change_invalidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'schema.cpp';source.write_text('reviewed schema')
            contract=root/'contract.json'
            contract.write_text(json.dumps(dict(model_type='deepseek_v4',kernel='KvQuantSparseAttnSharedkv',
                input_count=14,parameters={'1':'ori_kv','2':'cmp_kv'},scope='consumer only',
                sources=[dict(path='schema.cpp',sha256=file_info(source)['sha256'])])))
            model=dict(runtime_evidence=dict(runtime_root=tmp,model_fields={'model_type':'deepseek_v4'}),
                       forwards=[dict(device_forward_id='f',role_verified=True,cpu_step_ids=['s'],role='main_candidate')])
            shapes=['32,128,512','30718,128,1,640','']+['']*11
            dtypes=['DT_BF16','DT_FLOAT8_E4M3FN','DT_UNDEFINED']+['DT_UNDEFINED']*11
            formats=['ND','ND','NULL']+['NULL']*11
            kernel=dict(status='matched',owner='s',device_forward_ids=['f'],source_event_id='e',csv_line=2,
                raw={'Name':'KvQuantSparseAttnSharedkv','Input Shapes':';'.join(shapes),
                     'Input Data Types':';'.join(dtypes),'Input Formats':';'.join(formats)})
            with patch.object(kv_evidence,'CONTRACT',contract):
                data=kv_evidence.collect(model,[kernel])
                self.assertEqual(len(data['rows']),1)
                self.assertEqual(data['rows'][0]['parameter'],'ori_kv')
                self.assertEqual(data['rows'][0]['input_index'],1)
                kernel['owner']='other'
                self.assertEqual(kv_evidence.collect(model,[kernel])['rows'],[])
                kernel['owner']='s'
                kernel['raw']['Input Shapes']='32;40'
                self.assertEqual(kv_evidence.collect(model,[kernel])['rows'],[])
                source.write_text('changed schema')
                self.assertEqual(kv_evidence.collect(model,[kernel])['status'],'unavailable')


if __name__ == '__main__':
    unittest.main()
