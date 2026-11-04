"""Validate the actual renderer's lane mapping and nanosecond arithmetic."""
import re
import shutil
import subprocess
import unittest

from profiling_analyze.workload_html import _JS


@unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
class RankSwimlaneTests(unittest.TestCase):
    def test_shared_colors_real_boundaries_missing_steps_and_selection(self):
        code = re.search(r'^function boundary\(.*$', _JS, re.M)[0] + '\n'
        code += _JS[_JS.index('function stepLaneColor('):_JS.index('function alignmentSwimlanes(')]
        code += r'''
const assert=require('node:assert/strict');
const obj=x=>x&&typeof x==='object'?x:{};
const array=x=>Array.isArray(x)?x:[];
const base=1789006539822322972n;
const step=(id,start,end)=>({step_id:id,model_start_ns:String(base+BigInt(start)),model_end_ns:String(base+BigInt(end))});
const reports=[{rank_id:'a',steps:[step('a0',0,10),step('a1',101,201)]},
 {rank_id:'b',steps:[step('b0',5,15),step('b1',121,221),{step_id:'b2'}]}];
const data={rank_ids:['a','b'],alignment:{groups:[
 {aligned_step_id:'g0',status:'confirmed',members:[{rank_id:'a',step_id:'a0'},{rank_id:'b',step_id:'b0'}]},
 {aligned_step_id:'g1',status:'confirmed',members:[{rank_id:'a',step_id:'a1'},{rank_id:'b',step_id:'b1'}]}]},
 selection:{rows:[{aligned_step_id:'g0',included:false,exclusion_reasons:['first_step:a']},
 {aligned_step_id:'g1',included:true,exclusion_reasons:[]}]}};
const original=JSON.stringify(reports),lanes=alignmentLaneData(data,reports,'model');
assert.equal(lanes.origin,base);assert.equal(lanes.end-base,221n);
assert.equal(lanes.lanes[1].missing,1,'Missing boundary is not an invented interval');
const a=lanes.lanes[0].bars,b=lanes.lanes[1].bars;
assert.equal(a[0].color,b[0].color);assert.equal(a[1].color,b[1].color);
assert.notEqual(a[0].color,a[1].color,'Different steps have different colors');
assert.equal(b[1].start-a[1].start,20n,'Keep real cross-rank offsets; do not snap steps into columns');
assert.equal(a[1].end-a[1].start,100n,'Subtract nanosecond integers before Number conversion');
assert.equal(a[0].included,false);assert.equal(b[1].included,true);
assert.deepEqual(a[0].reasons,['first_step:a']);
assert.equal(alignmentLaneData(data,reports,'draft').origin,null);
assert.equal(JSON.stringify(reports),original,'Visualization does not modify source data');
assert.equal(new Set(Array.from({length:45},(_,i)=>stepLaneColor(i))).size,45);
console.log('passed');
'''
        result = subprocess.run([shutil.which('node')], input=code, text=True, encoding='utf-8', capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

