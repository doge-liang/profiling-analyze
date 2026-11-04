import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from profiling_analyze.__main__ import main
from profiling_analyze.attribution import build_associations, export_associations, load_associations
from profiling_analyze.runtime_evidence import attach_runtime_evidence, script_parameters


class RuntimeEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root / 'run.sh'
        self.script.write_text("# --speculative-config '{\"method\":\"mtp\"}'\n"
                               "vllm serve model --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7}' \\\n"
                               "--compilation_config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' --async-scheduling\n", encoding='utf-8')
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps({'model_type':'deepseek_v4','num_hidden_layers':8}),encoding='utf-8')
        self.source = self.root / 'source.py'
        self.source.write_text('reviewed synthetic source',encoding='utf-8')
        contract = {'adapter':'synthetic_test_contract','files':{key:{'path':'source.py',
                    'sha256':hashlib.sha256(self.source.read_bytes()).hexdigest(),'symbols':[]}
                    for key in ('runner','worker','graph','dispatch','graph_mode','layer','dspark','proposer','spec_config','output')}}
        self.contract = self.root / 'contract.json'
        self.contract.write_text(json.dumps(contract),encoding='utf-8')
        self.patch = patch('profiling_analyze.runtime_evidence.CONTRACT_PATH', self.contract)
        self.patch.start(); self.addCleanup(self.patch.stop)

    def fixture(self):
        def host(name, start, dur, ident, parent=None):
            args={'Python id':ident}
            if parent is not None: args['Python parent id']=parent
            return dict(ph='X',name=name,pid=1,tid=2,ts=start,dur=dur,args=args)
        es=[host('model_runner_v1.py(1): execute_model',0,10,1),
            host('model_runner_v1.py(2): _model_forward',1,8,2,1),
            host('torch_npu/npu/graphs.py(1): replay',2,3,3,2),
            host('model_runner_v1.py(3): sample_tokens',11,10,4),
            host('/deepseek_v4/dspark.py(1): forward',12,5,5,4)]
        m=build_associations(es,'r')
        sid=m['steps'][0]['cpu_step_id']
        m['steps'][0]['sample_event_id']='r:event:3'
        m['forwards']=[{'device_forward_id':'r:forward:0','role':'main_candidate','cpu_step_ids':[sid],
                       'role_verified':False,'phase':'unknown','member_indices':[]},
                      {'device_forward_id':'r:forward:1','role':'draft_mtp_candidate','cpu_step_ids':[sid],
                       'role_verified':False,'phase':'unknown','source_call_index':4,'member_indices':[]}]
        m['association_chains']=[{'kind':'graph_activation','cpu_step_ids':[sid],'device_forward_id':'r:forward:0'},
                                  {'kind':'execute_sample_state','cpu_step_ids':[sid]}]
        return es,m

    def test_script_ignores_comments_never_executes(self):
        flags=script_parameters(self.script)
        self.assertEqual(flags['--speculative-config']['method'],'dspark')
        self.assertTrue(flags['--async-scheduling'])
        self.assertEqual(flags['--compilation_config']['cudagraph_mode'],'FULL_DECODE_ONLY')

    def test_confirmed_role_is_not_membership_clock_or_request_certification(self):
        es,m=self.fixture(); before=copy.deepcopy(m)
        attach_runtime_evidence(m,es,self.root,self.script,self.config)
        self.assertEqual(m['steps'][0]['phase'],'decode_path')
        self.assertEqual(m['steps'][0]['request_phase'],'unknown')
        self.assertEqual(m['steps'][0]['execution_contract'],'source_confirmed_trace_matched')
        self.assertTrue(all(f['role_verified'] for f in m['forwards']))
        self.assertEqual(m['steps'][0]['association_confidence'],before['steps'][0]['association_confidence'])
        self.assertEqual(m['steps'][0]['clock_comparability'],'unverified')
        self.assertTrue(m['steps'][0]['excluded_from_complete_latency'])
        self.assertEqual(m['events'],before['events'])
        self.assertIn('P/D',next(x for x in m['runtime_evidence']['rules'] if x['rule']=='decode_phase')['remaining'])

    def test_changed_source_never_confirms(self):
        es,m=self.fixture();self.source.write_text('changed runtime code',encoding='utf-8')
        attach_runtime_evidence(m,es,self.root,self.script,self.config)
        self.assertEqual(m['steps'][0]['phase'],'unknown')
        self.assertFalse(any(f['role_verified'] for f in m['forwards']))
        self.assertTrue(all(v['status']=='source_changed_review_required' for v in m['runtime_evidence']['sources'].values()))

    def test_missing_replay_parent_and_non_decode_mode_do_not_promote_phase(self):
        for break_parent in (True,False):
            es,m=self.fixture()
            if break_parent: es[2]['args']['Python parent id']=999
            else: self.script.write_text('vllm serve model --compilation_config \'{"cudagraph_mode":"FULL"}\'\n',encoding='utf-8')
            attach_runtime_evidence(m,es,self.root,self.script,self.config)
            self.assertEqual(m['steps'][0]['phase'],'unknown')

    def test_bad_configs_and_repeated_flags_are_rejected(self):
        es,m=self.fixture()
        self.script.write_text("vllm serve model --speculative-config '[]'",encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'must be objects'):
            attach_runtime_evidence(m,es,self.root,self.script,self.config)
        self.script.write_text('vllm serve model --async-scheduling --async-scheduling',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'repeated'):script_parameters(self.script)

    def test_round_trip_validates_source_and_artifact(self):
        es=[dict(ph='X',name='model_runner_v1.py(1): execute_model',pid=1,tid=1,ts=0,dur=1,args={})]
        m=build_associations(es,'r');attach_runtime_evidence(m,es,self.root,self.script,self.config)
        out=self.root/'out';export_associations(m,out)
        self.assertTrue((out/'runtime_evidence.json').is_file())
        self.assertEqual(load_associations(out/'step_attribution.json',es),m)
        self.source.write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'does not match'):load_associations(out/'step_attribution.json',es)

    def test_cli_requires_all_runtime_paths_and_separate_output(self):
        profile=self.root/'profile';profile.mkdir()
        (profile/'trace_view.json').write_text('[]',encoding='utf-8')
        cases=[['--runtime-root',str(self.root)],['--runtime-root',str(self.root),'--runtime-script',str(self.script),'--runtime-config',str(self.config)]]
        for extra in cases:
            with self.assertRaises(SystemExit) as error,contextlib.redirect_stderr(io.StringIO()):
                main(['steps','--profile',str(profile),'--output',str(self.root/'output'),*extra])
            self.assertEqual(error.exception.code,2)


if __name__=='__main__':unittest.main()
