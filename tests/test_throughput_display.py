import shutil
import subprocess
import unittest

from profiling_analyze.throughput_html import THROUGHPUT_JS


@unittest.skipUnless(shutil.which('node'), 'Node unavailable')
class ThroughputTests(unittest.TestCase):
    def test_output_cadence_keeps_precision_and_does_not_bridge_exclusions(self):
        code = r'''
const assert=require('node:assert/strict');
''' + THROUGHPUT_JS + r'''
const origin=1789006539898906900n;
const steps=[0,1,2,3].map(i=>({step_id:String(i),execute_start_ns:String(origin+BigInt(i)*100000000n),host_duration_ns:120000000,host_duration_reason:'same_host_pid_canonical_output_link'}));
let c=mtpCadence(steps,steps.slice(1));assert.equal(c.mean_ns,100000000);assert.equal(c.pairs.length,2);
assert.equal(4*1e9/c.mean_ns*(1+7*0.6),208);
assert.equal(mtpCadence(steps,[steps[0],steps[2]]).pairs.length,0);
assert.equal(mtpCadence(steps,[steps[1]]).mean_ns,null);
steps[2].host_duration_reason='unverified';assert.equal(mtpCadence(steps,steps.slice(1)).mean_ns,null);
steps[2].host_duration_reason='same_host_pid_canonical_output_link';steps[2].host_duration_ns=null;assert.equal(mtpCadence(steps,steps.slice(1)).mean_ns,null);
'''
        result = subprocess.run([shutil.which('node')], input=code, text=True,
                                encoding='utf-8', capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
