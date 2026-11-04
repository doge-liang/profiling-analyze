import unittest
from profiling_analyze import pmu_metrics as pmu


class PipelinePMUTests(unittest.TestCase):
    def summarize(self, raws):
        acc=pmu.empty()
        for raw in raws:pmu.add(acc,pmu.observation(raw))
        return pmu.finish(acc,len(raws))

    def test_cycle_weighting_is_not_mean_ratio_or_task_duration_weighting(self):
        result=self.summarize([
            {'aic_mte2_time(us)':9,'aic_mte2_ratio':.9,'aic_total_cycles':100,'Duration(us)':1000},
            {'aic_mte2_time(us)':1,'aic_mte2_ratio':.1,'aic_total_cycles':900,'Duration(us)':1},
        ])
        field=result['fields']['aic_mte2_time(us)']
        self.assertAlmostEqual(field['ratio'],.18)
        self.assertEqual(field['total_us'],10)
        self.assertEqual(field['total_cycles'],1000)
        self.assertIsNone(result['total_ns'])

    def test_cores_and_pipelines_remain_separate(self):
        result=self.summarize([{'aic_total_cycles':100,'aiv_total_cycles':1000,
            'aic_mte2_ratio':.8,'aiv_mte2_ratio':.2,'aiv_mte3_ratio':.9}])
        f=result['fields']
        self.assertEqual(f['aic_mte2_time(us)']['total_cycles'],100)
        self.assertEqual(f['aiv_mte2_time(us)']['total_cycles'],1000)
        self.assertAlmostEqual(f['aiv_mte3_time(us)']['ratio'],.9)
        self.assertIsNone(result['total_ns'])

    def test_missing_zero_and_inactive_cores_have_distinct_denominators(self):
        result=self.summarize([
            {'aic_mte2_time(us)':0,'aic_mte2_ratio':0,'aic_total_cycles':100},
            {'aic_mte2_time(us)':0,'aic_mte2_ratio':0,'aic_total_cycles':0},
            {'aic_mte2_time(us)':'N/A','aic_mte2_ratio':'N/A','aic_total_cycles':900},
            {'aic_mte2_time(us)':1,'aic_mte2_ratio':1.2,'aic_total_cycles':900},
        ])
        f=result['fields']['aic_mte2_time(us)']
        self.assertEqual((f['valid_kernels'],f['ratio_kernels'],f['total_cycles']),(3,1,100))
        self.assertEqual(f['ratio'],0)
        self.assertEqual(result['eligible_kernels'],4)

    def test_no_records_is_missing_not_zero_percent(self):
        self.assertIsNone(self.summarize([])['fields']['aic_mte2_time(us)']['ratio'])
