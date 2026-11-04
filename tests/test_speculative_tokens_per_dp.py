import json
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node unavailable')
class SpeculativeTokensPerDpTests(unittest.TestCase):
    def test_configured_upper_bound_is_independent_of_node_dp_and_acceptance(self):
        source=(Path(__file__).resolve().parents[1]/'profiling_analyze/templates/device/report.js').read_text(encoding='utf-8')
        helper='function speculativeTokensPerDp(c){'+source.split('function speculativeTokensPerDp(c){',1)[1].split('\n}',1)[0]+'\n}'
        code=helper+r'''
const assert=require('node:assert/strict');
const c={workload:{batch_size:4,batch_scope:'per_dp',local_batch_size:32},deployment:{dp:16,dp_local:8},speculation:{enabled:true,num_speculative_tokens:3,acceptance_rate_assumption:0.2}};
assert.equal(speculativeTokensPerDp(c),16);
c.deployment.dp_local=2;c.workload.local_batch_size=8;c.speculation.acceptance_rate_assumption=0.9;
assert.equal(speculativeTokensPerDp(c),16);
c.speculation.num_speculative_tokens=7;assert.equal(speculativeTokensPerDp(c),32);
c.workload.batch_size=8;assert.equal(speculativeTokensPerDp(c),64);
c.speculation.num_speculative_tokens=0;assert.equal(speculativeTokensPerDp(c),8);
c.speculation.enabled=false;assert.equal(speculativeTokensPerDp(c),null);
c.speculation.enabled=true;delete c.speculation.num_speculative_tokens;assert.equal(speculativeTokensPerDp(c),null);
c.speculation.num_speculative_tokens=7;c.workload.batch_scope='global';assert.equal(speculativeTokensPerDp(c),null);
c.workload.batch_scope='per_dp';c.workload.batch_size=0;assert.equal(speculativeTokensPerDp(c),null);
c.workload.batch_size=Number.MAX_SAFE_INTEGER;assert.equal(speculativeTokensPerDp(c),null);
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
