import json
import unittest
from pathlib import Path
from unittest.mock import patch
from profiling_analyze.resource_estimates import load_hardware, ResourceEstimator, QUANT, BATCH, DENSE, GROUPED, DEFAULT_HARDWARE
from tests.support import scratch_directory


def kernel(name=QUANT):
    return {'Name':name,'Input Shapes':'"2,3;4,3;4,1;2,1"',
            'Input Data Types':'DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0',
            'Input Formats':'ND;ND;ND;ND','Output Shapes':'"2,4"',
            'Output Data Types':'DT_BF16','Output Formats':'ND','HF32 Eligible':'NO'}


class ResourceEstimateTests(unittest.TestCase):
    def estimator(self, hardware=None):
        e=ResourceEstimator({},hardware or load_hardware())
        for value in e.source_evidence.values():value['confirmed']=True
        return e

    def test_default_is_explicit_assumption_no_precision_aliases(self):
        h=load_hardware()
        self.assertEqual(h['name'],'DV200 1.8G')
        self.assertEqual(h['source'],'default_assumption_not_measured_hardware')
        self.assertEqual(h['peak_tflops'],{'fp16':1770,'fp8':3540,'fp4':14160})
        self.assertNotIn('bf16',h['peak_tflops'])
        self.assertEqual(h['counter_time_semantics'],'unverified')

    def test_hardware_rejects_invalid_numbers_keys_and_duplicates(self):
        valid=json.loads(DEFAULT_HARDWARE.read_text(encoding='utf-8'))
        with scratch_directory() as d:
            p=Path(d)/'hw.json'
            for bad in (0,-1,float('nan'),float('inf'),True,'1800'):
                h=dict(valid,hbm_bandwidth_bytes_s=bad);p.write_text(json.dumps(h),encoding='utf-8')
                with self.assertRaises(ValueError):load_hardware(p)
            p.write_text('{"name":"x","name":"y"}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Duplicate'):load_hardware(p)
            h=dict(valid,counter_time_semantics='per_kernel_time');p.write_text(json.dumps(h),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'evidence'):load_hardware(p)

    def test_no_hardware_input_is_merged_into_user_specification(self):
        with scratch_directory() as d:
            p=Path(d)/'hardware.json'
            config=json.loads(DEFAULT_HARDWARE.read_text(encoding='utf-8'))
            config['peak_tflops']={'fp8':2000}
            config['counter_time_semantics']='per_kernel_time'
            config['counter_time_semantics_evidence']='Caller-provided documentation reference'
            p.write_text(json.dumps(config),encoding='utf-8')
            h=load_hardware(p)
            self.assertEqual(h['source'],'user_supplied_specification')
            self.assertEqual(h['peak_tflops'],{'fp8':2000})
            self.assertEqual(h['counter_time_semantics'],'per_kernel_time')

    def test_quantized_matrix_body_and_logical_scale_io(self):
        r=self.estimator()(kernel())
        self.assertEqual(r['flops'],48)
        self.assertAlmostEqual(r['normalized_compute_ns'],48/(3540*1000))
        self.assertEqual(r['logical_read_bytes'],6+12+4+2)
        self.assertEqual(r['logical_write_bytes'],16)
        self.assertEqual(r['compute_dtype'],'fp8')
        self.assertEqual(r['source_type'],'estimated')

    def test_batch_permutation_uses_logical_axes(self):
        r=kernel(BATCH);r.update({'Input Shapes':'2,5,3;5,3,4;2,5,1;5,1,4', 'Output Shapes':'2,5,4'})
        v=self.estimator()(r)
        self.assertEqual(v['flops'],2*5*2*4*3)
        r['Output Shapes']='5,2,4'
        self.assertIsNone(self.estimator()(r)['flops'])

    def test_missing_peak_does_not_erase_flops_or_alias_precision(self):
        for dtype,precision in [('DT_BF16','bf16'),('FLOAT','fp32')]:
            r=kernel(DENSE);r['Input Shapes']='2,3;4,3';r['Input Data Types']=dtype+';'+dtype;r['Input Formats']='ND;ND'
            v=self.estimator()(r)
            self.assertEqual(v['flops'],48)
            self.assertEqual(v['compute_dtype'],precision)
            self.assertIsNone(v['normalized_compute_ns'])
            self.assertIn('precision_peak_not_supplied:'+precision,v['reasons'])
        r['HF32 Eligible']='YES'
        self.assertIsNone(self.estimator()(r)['flops'])

    def test_unknown_groups_layouts_dynamic_shapes_and_source_rejected(self):
        self.assertIsNone(self.estimator()(kernel(GROUPED))['flops'])
        self.assertIsNone(self.estimator()(kernel('Attention'))['logical_read_bytes'])
        self.assertIsNone(ResourceEstimator({},load_hardware())(kernel())['flops'])
        r=kernel();r['Input Shapes']='-1,3;4,3;4,1;2,1'
        self.assertIsNone(self.estimator()(r)['flops'])
        r=kernel();r['Input Formats']='FRACTAL_NZ;ND;ND;ND'
        self.assertIsNone(self.estimator()(r)['flops'])
        r=kernel();r['Output Data Types']='DT_FLOAT4_E2M1'
        v=self.estimator()(r)
        self.assertEqual(v['flops'],48)
        self.assertIsNone(v['logical_write_bytes'])
        self.assertIsNone(v['logical_read_bytes'])

    def test_shapes_not_duration_determine_work_and_custom_peak_explicit(self):
        h=load_hardware();h['peak_tflops']['bf16']=123
        r=kernel(DENSE);r.update({'Input Shapes':'2,3;3,4','Input Formats':'ND;ND',
                                 'Input Data Types':'DT_BF16;DT_BF16','Duration(us)':'999'})
        v=self.estimator(h)(r)
        self.assertAlmostEqual(v['normalized_compute_ns'],48/123000)
        self.assertEqual(v['logical_read_bytes'],36)


if __name__=='__main__':unittest.main()
