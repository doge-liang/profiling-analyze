import csv
import hashlib
from pathlib import Path
import unittest

from profiling_analyze.extrapolation_operators import measured_resources
from tests.support import scratch_directory


class ExtrapolationOperatorTests(unittest.TestCase):
    def test_resource_values_use_device_template_pmu_math_and_unique_whole_calls(self):
        with scratch_directory() as folder:
            path=Path(folder)/'kernel_details.csv'
            rows=[dict(Name='Matmul',Type='Matmul',**{'Stream ID':'1','Accelerator Core':'AI_CORE',
                'Task ID':str(task),'Start Time(us)':str(start),'Duration(us)':str(duration),
                'aic_mac_ratio':str(ratio),'aic_total_cycles':str(cycles),'aic_mac_time(us)':str(time),
                'aiv_total_cycles':'0','aiv_vec_ratio':'0','aiv_vec_time(us)':'0'})
                for task,start,duration,ratio,cycles,time in [(1,1000,10,.1,100,4),(2,1020,5,.3,300,8),(3,1038,5,.9,100,20)]]
            with path.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows([rows[0],rows[0],*rows[1:]])
            capture=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            measurement=dict(rounds=[dict(layers=[dict(role='main',attention='HCA',layer=1,start_ns='1000000',end_ns='1040000')])])
            resources,reason=measured_resources(capture,measurement,{('main','HCA'):[1]})
            self.assertIsNone(reason)
            value=next(iter(resources.values()))
            self.assertAlmostEqual(value['ratios'][0],.25)
            self.assertEqual(value['times_us'][0],12)
            self.assertIsNone(value['ratios'][1])
            self.assertEqual(value['times_us'][1],0)
            self.assertEqual(value['coverage'][0]['time_calls'],2)

    def test_unavailable_or_changed_csv_is_visible(self):
        with scratch_directory() as folder:
            path=Path(folder)/'missing.csv'
            data,reason=measured_resources(dict(path=str(path),sha256='original'),{}, {})
            self.assertFalse(data)
            self.assertIn('不可用',reason)
            path.write_text('changed',encoding='utf-8')
            data,reason=measured_resources(dict(path=str(path),sha256='original'),{}, {})
            self.assertFalse(data)
            self.assertIn('哈希',reason)


if __name__=='__main__':
    unittest.main()
