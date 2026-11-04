import shutil
import subprocess
import unittest
from profiling_analyze.structure_html import STRUCTURE_JS


@unittest.skipUnless(shutil.which('node'), 'Node unavailable')
class MTPDisplayTests(unittest.TestCase):
    def test_method_specific_layers_keep_original_model_field(self):
        start=STRUCTURE_JS.index('function structureConditions(){')
        end=STRUCTURE_JS.index('\nfunction ',start+1)
        function=STRUCTURE_JS[start:end]
        code=r'''
const assert=require('node:assert/strict'),obj=x=>x&&typeof x==='object'?x:{},array=x=>Array.isArray(x)?x:[],text=x=>typeof x==='object'?JSON.stringify(x):String(x),numeric=x=>x==null?null:Number(x);
const meta={},assets={},nodes={},$=id=>nodes[id]||(nodes[id]={id}),reset=$,pre=()=>{},link=()=>{},note=()=>{},supplementaryInputSummary=()=>'',supplementaryKVSummary=()=>'',supplementaryReports=()=>[];
let shown=[];function table(element,headers,rows){if(element.id==='test-condition-summary')shown=rows;}
const D={test_conditions:{models:{target:{num_nextn_predict_layers:1}},speculation:{method:'dspark',num_speculative_tokens:7},runtime_derived_config:{dspark_layer_count:3}}};
'''+function+r'''
const row=()=>shown.find(r=>r[0].includes('MTP')&&r[0].includes('层数'));
structureConditions();assert.equal(row()[0],'Draft 层数（DSpark MTP）');assert.equal(row()[1],'3');
assert.equal(shown.filter(r=>r[0].includes('层数')&&/Draft|MTP/.test(r[0])).length,1);
assert.equal(shown.find(r=>r[0]==='候选 token 数')[1],'7');
assert.equal(D.test_conditions.models.target.num_nextn_predict_layers,1);
delete D.test_conditions.runtime_derived_config;structureConditions();assert.equal(row()[1],'未提供');
D.test_conditions.speculation.method='deepseek_mtp';D.test_conditions.models.draft={num_hidden_layers:2};structureConditions();assert.equal(shown.find(r=>r[0]==='Draft 层数')[1],'2');assert.equal(D.test_conditions.models.target.num_nextn_predict_layers,1);delete D.test_conditions.models.draft;
D.test_conditions.speculation.method='dspark';D.test_conditions.speculation.draft_layers=4;structureConditions();assert.equal(row()[1],'4');
D.test_conditions.speculation.mtp_layers=5;structureConditions();assert.equal(row()[1],'Draft 4 / MTP 5（配置不一致）');
'''
        result=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
