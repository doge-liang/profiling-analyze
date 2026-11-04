import shutil
import subprocess
import unittest

from profiling_analyze.metric_html import METRIC_JS
from profiling_analyze.workload_html import _JS


@unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
class MetricPresentationTests(unittest.TestCase):
    def test_units_and_denominators_keep_mean_sum_and_ratio_distinct(self):
        helpers = _JS[_JS.index('const $='): _JS.index('function localPath(')]
        script = helpers + METRIC_JS + r'''
const assert=require('node:assert/strict');
for(const unit of ['byte','bytes','B']){
 assert.equal(summaryMetricValue({value:155464687744,unit}),'155.46 GB');
 assert.equal(summaryMetricValue({value:0,unit}),'0 B');
}
for(const unit of ['byte/s','bytes/s','bytes_s','B/s'])
 assert.equal(summaryMetricValue({value:68621224035.9365,unit}),'68.62 GB/s');
assert.equal(summaryMetricValue({value:18800000000000,unit:'byte/s'}),'18.8 TB/s');
assert.equal(summaryMetricValue({value:0,unit:'%'}),'0%');
assert.equal(summaryMetricValue({value:null,unit:'ns'}),'未测量');
assert.equal(summaryMetricValue({value:undefined,unit:'ns'}),'未测量');
assert.equal(summaryMetricValue({value:null,status:'not_applicable'}),'不适用');
assert.equal(summaryMetricValue({value:17005/34,unit:'ns'}),'0 ms');
const metric={value:38214600,unit:'ns',denominator:{kind:'sum_per_step_scope_spans',value:2303149700,unit:'ns'},coverage:{observed_step_count:34,selected_step_count:40}};
const before=JSON.stringify(metric);
for(const key of ['busy_ns','gap_ns']){
 const basis=summaryMetricBasis(key,metric);
 assert.equal(basis[0],'轮均值 · 分母：34 个有效 step');
 assert.equal(basis[1],'有效 step：34 / 40');
}
assert.equal(summaryMetricBasis('busy_ns',{...metric,coverage:{selected_step_count:40}})[0],'轮均值 · 分母：有效 step 数未提供');
assert.equal(summaryMetricBasis('host_duration_ns',{...metric,denominator:{kind:'observed_host_step_count',value:12}})[0],'轮均值 · 分母：12 个有效 step');
assert.equal(summaryMetricBasis('main_to_draft_gap_ns',{...metric,denominator:{kind:'eligible_step_count',value:8},coverage:{eligible_step_count:8,selected_step_count:40}})[0],'轮均值 · 分母：8 个有效 step');
for(const key of ['logical_read_bytes','logical_write_bytes','communication_union_ns','communication_overlap_ns'])
 assert.equal(summaryMetricBasis(key,metric)[0],'累计值 · 无需分母');
assert.equal(summaryMetricBasis('communication_pct',metric)[0],'比例 · 分母：2,303.15 ms（累计设备侧执行耗时）');
assert.equal(summaryMetricBasis('logical_bandwidth_pct',{denominator:{kind:'hardware_hbm_bandwidth',value:18800000000000,unit:'byte/s'}})[0],'比例 · 分母：18.8 TB/s（HBM 规格带宽）');
assert.equal(summaryMetricSource({source_type:'measured',status:'available'}),'实测 · 可用');
assert.equal(summaryMetricSource({source_type:'estimated_supported_subset',status:'estimated_supported_subset'}),'已支持算子估算');
assert.equal(JSON.stringify(metric),before);
'''
        result = subprocess.run([shutil.which('node'), '-e', script],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
