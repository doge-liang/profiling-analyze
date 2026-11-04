import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path
from profiling_analyze.device_speculation import estimate,scenario_defaults,SCENARIO_JS


class SpeculationTests(unittest.TestCase):
    def test_formula_units_and_target_budget(self):
        result=estimate(8,.6,58,32,12)
        self.assertAlmostEqual(result['n_eff'],5.8)
        self.assertAlmostEqual(result['tpot_ms'],10)
        self.assertAlmostEqual(result['throughput_tokens_s'],3200)
        self.assertAlmostEqual(result['max_round_interval_ms'],69.6)
        self.assertTrue(result['meets_target'])
        self.assertAlmostEqual(result['target_min_throughput'],1000*32/12)
        self.assertFalse(estimate(8,.6,70,32,12)['meets_target'])
        self.assertEqual(estimate(8,.6,58,1)['tpot_ms'],estimate(8,.6,58,128)['tpot_ms'])

    def test_acceptance_extremes_and_missing_inputs(self):
        self.assertEqual(estimate(8,0,10)['n_eff'],1)
        self.assertEqual(estimate(8,1,10)['n_eff'],9)
        self.assertEqual(estimate(0,.6,10)['n_eff'],1)
        result=estimate(8,.6,None)
        self.assertIsNone(result['tpot_ms']);self.assertIsNone(result['throughput_tokens_s'])
        self.assertIsNone(estimate(None,.6,10)['n_eff'])
        self.assertIsNotNone(estimate(8,.6,58)['throughput_per_batch'])
        self.assertIsNone(estimate(8,.6,58)['throughput_tokens_s'])

    def test_invalid_values_and_no_layer_count_substitution(self):
        for args in [(-1,.6,10),(1.5,.6,10),(8,1.1,10),(8,-.1,10),(8,.6,0),(8,.6,math.inf),(8,.6,10,0),(8,.6,10,2.5),(8,.6,10,1,0)]:
            with self.assertRaises(ValueError):estimate(*args)
        defaults=scenario_defaults({'speculation':{'draft_layers':3}})
        self.assertEqual(defaults['s'],8);self.assertIsNone(defaults['batch'])
        self.assertIn('假设',defaults['s_source'])
        self.assertEqual(scenario_defaults({'speculation':{'num_speculative_tokens':7}})['s'],7)

    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_browser_math_matches_python(self):
        cases=[[8,.6,58,32,12],[8,0,100,None,None],[8,1,100,1,None],[0,.6,20,4,10],[8,.6,None,None,10],[None,.6,10,4,10]]
        code=SCENARIO_JS+'\nconsole.log(JSON.stringify('+json.dumps(cases)+'.map(a=>estimateSpeculation(...a))));'
        p=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        for args,actual in zip(cases,json.loads(p.stdout)):
            expected=estimate(*args)
            for key,value in expected.items():
                if value is None:self.assertIsNone(actual[key])
                elif isinstance(value,bool):self.assertEqual(actual[key],value)
                else:self.assertAlmostEqual(actual[key],value)

    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_real_katex_parses_dynamic_formulas(self):
        bundle=Path(__file__).resolve().parents[1]/'profiling_analyze/vendor/katex/katex.min.js'
        code='const katex=require('+json.dumps(str(bundle))+');\n'+SCENARIO_JS+r'''
const groups=[[8,.6,5.8],[0,0,1],[null,null,null]];
const rendered=groups.map(args=>scenarioFormulaExpressions(...args).map(e=>katex.renderToString(e.tex,{displayMode:true,throwOnError:true,strict:'error',trust:false})));
if(rendered.some(group=>group.length!==4))throw Error('Wrong formula count');
if(!rendered[0][1].includes('mfrac')||!rendered[0][2].includes('mfrac'))throw Error('Fractions missing');
if(!rendered[0][0].includes('msub'))throw Error('Subscript missing');
console.log(katex.version);
'''
        p=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(p.stdout.strip(),'0.19.1')
