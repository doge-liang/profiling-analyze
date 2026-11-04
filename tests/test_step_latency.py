"""Exercise the report's actual chart JavaScript with recorded SVG primitives."""
import json
import re
import shutil
import subprocess
import unittest

from profiling_analyze.workload_html import _JS


@unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
class StepLatencyTests(unittest.TestCase):
    def test_scope_values_missing_segments_and_step_selection(self):
        start = _JS.index('function stepLatency(){')
        end = _JS.index('\nconst stageOverviewCatalog=', start)
        functions = '\n'.join(re.search(r'^function ' + name + r'\(.*$', _JS, re.M)[0]
                              for name in ('boundary', 'duration'))
        constants = '\n'.join(re.search(r'^const ' + name + r'=.*$', _JS, re.M)[0]
                              for name in ('numeric', 'fmt', 'ms', 'scopeLabel'))
        harness = r'''
const assert=require('node:assert/strict');
const obj=x=>x&&typeof x==='object'?x:{};
const state={scope:'model',sectionSteps:{overview:'overview'}},firstId='s0';
const chronological=[2e6,4e6,null,8e6,6e6].map((ns,i)=>({step_id:'s'+i,model_span_ns:ns,main_span_ns:ns===null?null:ns/2,draft_span_ns:ns===null?null:0}));
let marks=[],clicked=null;
const notice={textContent:''};
const $=id=>id==='detail-scope'?{value:state.scope}:id==='detail-step'?{value:'all'}:notice;
const structureState={step:null};
const structureReport=()=>({rank_id:'0',steps:chronological});
const structureSteps=r=>r.steps;
const structureRank=()=>{clicked=structureState.step;};
const reset=()=>{marks=[];return {};};
const empty=(p,message)=>{marks.push({tag:'empty',content:message});};
const svg=()=>({});
const shape=(parent,tag,attrs,content)=>{const m={parent,tag,attrs,content};marks.push(m);return m;};
const selectable=(g,kind,id,callback)=>{g.stepId=id;g.click=callback;};
const chooseStep=(id,section)=>{assert.equal(section,'overview');clicked=id;};
stepLatency();
assert.equal(marks.filter(m=>m.tag==='polyline').length,2,'Missing step must break the line');
const points=marks.filter(m=>m.stepId);
assert.deepEqual(points.map(p=>p.stepId),['s0','s1','s3','s4'],'First is included and missing values are not plotted');
assert(points[0].attrs['aria-label'].includes('2 ms'));
assert(points[2].attrs['aria-label'].includes('8 ms'));
assert(marks.some(m=>m.parent===points[0]&&m.tag==='circle'),'First step uses the same circular marker as other steps');
assert(!marks.some(m=>m.parent===points[0]&&m.tag==='rect'),'First step must not gain a special marker');
points[2].click();assert.equal(clicked,'s3');
const modelY=marks.find(m=>m.parent===points[1]&&m.tag==='circle').attrs.cy;
state.scope='main';structureState.step='s1';stepLatency();
const mainPoint=marks.find(m=>m.stepId==='s1');
assert(mainPoint.attrs['aria-label'].includes('2 ms'),'Scope must change the actual duration');
assert.equal(mainPoint.attrs['aria-pressed'],'true');
assert(marks.some(m=>m.parent===mainPoint&&m.tag==='circle'&&m.attrs.r===9));
state.scope='draft';stepLatency();
assert(marks.filter(m=>m.stepId).every(m=>m.attrs['aria-label'].includes('0 ms')),'Measured zero is retained');
assert(marks.filter(m=>m.tag==='circle').every(m=>Number.isFinite(m.attrs.cy)));
chronological.splice(0,chronological.length,{step_id:'only',model_span_ns:3e6});
state.scope='model';stepLatency();
assert.equal(marks.filter(m=>m.tag==='polyline').length,0);
assert.equal(marks.filter(m=>m.stepId).length,1,'Single step remains a visible point');
chronological[0].model_span_ns=null;stepLatency();assert(marks.some(m=>m.tag==='empty'));
console.log(JSON.stringify({passed:true}));
'''
        code = constants + '\n' + functions + '\n' + _JS[start:end] + '\n' + harness
        result = subprocess.run([shutil.which('node')], input=code, text=True,
                                encoding='utf-8', capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['passed'])
