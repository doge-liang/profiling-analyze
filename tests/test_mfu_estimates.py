import copy
import unittest
from pathlib import Path
from profiling_analyze.mfu_estimates import estimate,augment_payload,measurement_digest
from profiling_analyze.resource_estimates import DENSE,QUANT,BATCH,GROUPED

HW=dict(compute_scope='cube',bf16_tflops=432,fp8_tflops=865,total_fp8_tflops=919)
def sig(a='2,3;4,3',y='2,4',dtype='DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN',fmt='ND;ND'):
    return [a,dtype,fmt,y,'DT_BF16','ND']

class MfuEstimateTests(unittest.TestCase):
    def test_quant_input_precision_and_fma_convention(self):
        r=estimate(QUANT,sig(),HW)
        self.assertEqual(r['flops_low'],48)
        self.assertEqual(r['peak_tflops'],865)
        self.assertAlmostEqual(r['normalized_ns_low'],48/865000)
        self.assertEqual(r['basis'],'execution_shape')

    def test_batch_permutation_and_transpose_dimensions(self):
        self.assertEqual(estimate(BATCH,sig('2,5,3;5,3,4','2,5,4'),HW)['flops_low'],240)
        self.assertIsNone(estimate(BATCH,sig('2,5,3;5,3,4','5,2,4'),HW)['flops_low'])
        self.assertEqual(estimate(DENSE,sig('3,2;3,4','2,4'),HW)['flops_low'],48)

    def test_unknown_peak_keeps_flops_but_never_uses_vector_or_total_peak(self):
        r=estimate(DENSE,sig(dtype='FLOAT;FLOAT'),HW)
        self.assertEqual(r['flops_low'],48);self.assertIsNone(r['normalized_ns_low'])
        self.assertEqual(r['reason'],'fp32_mode_unknown')
        h=dict(HW);h.pop('fp8_tflops')
        self.assertIsNone(estimate(QUANT,sig(),h)['normalized_ns_low'])

    def test_group_capacity_is_not_work_and_model_scenarios_are_explicit(self):
        s=sig('7840,7168;14,224,512,16,32','7840,8192','DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1','ND;FRACTAL_NZ')
        unavailable=estimate(GROUPED,s,HW)
        self.assertIsNone(unavailable['flops_low'])
        c=dict(enabled=True,dp=16,ep=16,experts=224,batch=4,query_tokens_per_request={'target':8,'draft':7})
        r=estimate(GROUPED,s,HW,context=c,role='draft',execution_tokens=35)
        self.assertEqual(r['parameters']['m_low'],448)
        self.assertEqual(r['parameters']['m_high'],560)
        self.assertEqual(r['flops_high'],2*560*7168*8192)
        self.assertEqual(r['capacity_flops_upper'],r['flops_high']*14)
        self.assertEqual(r['basis'],'model_scenario')
        self.assertIsNone(estimate(GROUPED,s,HW,context=c,role='draft',execution_tokens=20)['normalized_ns_low'])

    def payload(self):
        return dict(variants=[dict(name=QUANT,signature=sig(),category='compute')],inputs=[],events=[[1,2,3]],
            calls=[dict(cycle_id='c',ordinal=0,role='target',group='whole',resources=dict(duration_ns=100),
                        operators=[[0,2,60,20,40,[],[],'e',4]]),
                   dict(cycle_id='c',ordinal=0,role='target',group='layer:0',resources=dict(duration_ns=80),
                        operators=[[0,2,60,20,40,[],[],'e',4]])],
            periods=[dict(cycle_id='c',ordinal=0,duration_ns=200,resources=dict(duration_ns=200))])

    def test_aggregation_does_not_count_whole_and_layer_twice_or_change_measurements(self):
        p=self.payload();before=measurement_digest(p)
        augment_payload(p,dict(hardware=dict(performance=HW)))
        result=p['periods'][0]['resources']['mfu']
        self.assertEqual(result['covered_count'],2)
        self.assertEqual(result['flops_low'],96)
        self.assertAlmostEqual(result['ratio_low'],96/865000/200)
        self.assertEqual(measurement_digest(p),before)
        first=copy.deepcopy(p);augment_payload(p,dict(hardware=dict(performance=HW)))
        self.assertEqual(p,first)

    def test_duplicate_whole_scope_is_rejected(self):
        p=self.payload();p['calls'].append(copy.deepcopy(p['calls'][0]))
        with self.assertRaisesRegex(ValueError,'double-count'):
            augment_payload(p,dict(hardware=dict(performance=HW)))

    def test_invalid_shapes_do_not_create_work(self):
        for s in [sig('-1,3;4,3'),sig('2,3;5,7'),sig(fmt='FRACTAL_NZ;ND')]:
            self.assertIsNone(estimate(QUANT,s,HW)['flops_low'])

    def test_ui_refresh_is_idempotent_and_does_not_duplicate_accumulation(self):
        from profiling_analyze.mfu_html import upgrade_script,TEMPLATES
        once=upgrade_script((TEMPLATES/'report.js').read_text(encoding='utf-8'),template=True)
        twice=upgrade_script(once,template=True)
        self.assertEqual(once,twice)
        self.assertEqual(once.count("const estimateKey=row[9]||'shape';"),1)
        self.assertEqual(once.count('meanPhase(a);scenario();mfuMethodology();'),1)

if __name__=='__main__':unittest.main()
