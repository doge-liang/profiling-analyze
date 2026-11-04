import csv
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from decimal import Decimal
from pathlib import Path
from profiling_analyze.__main__ import main
from profiling_analyze.communication import build_windows
from profiling_analyze.io import load_trace
from profiling_analyze.stages import performance_summary, read_kernels, write_csv
from tests.support import scratch_directory


class PipelineTests(unittest.TestCase):
    def make_profile(self, root):
        profile = root / 'input'
        profile.mkdir()
        names = ['HcPre', 'KvQuantSparseAttnSharedkv', 'HcPost', 'HcPre',
                 'MoeDistributeDispatchV3', 'MoeDistributeCombineV3', 'HcPost']
        rows = [{'Name': name, 'Stream ID': '1', 'Task ID': str(index),
                 'Start Time(us)': str(index), 'Duration(us)': '1'} for index, name in enumerate(names)]
        write_csv(profile / 'kernel_details.csv', rows, list(rows[0]))
        events = [dict(ph='X', name=name, ts=index, dur=1, pid=9, tid=1,
                       args={'Physic Stream Id': 1, 'connection_id': 9, 'Model Id': 1})
                  for index, name in enumerate(names)]
        events += [dict(ph='X', name='model_runner_v1.py(1): execute_model', ts=-2, dur=1, pid=1, tid=1),
                   dict(ph='X', name='model_runner_v1.py(1): sample_tokens', ts=-1, dur=1, pid=1, tid=1),
                   dict(ph='X', name='gpu_model_runner.py(1): get_output', ts=8, dur=1, pid=1, tid=2)]
        (profile / 'trace_view.json').write_text(json.dumps({'traceEvents': events}), encoding='utf-8')
        config = root / 'config.json'
        config.write_text(json.dumps({'num_hidden_layers': 1, 'compress_ratios': [0]}), encoding='utf-8')
        return profile, config

    def test_all_cli_scenarios(self):
        with scratch_directory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            profile, config = self.make_profile(root)
            for command in ('stages', 'copies', 'communication'):
                argv = [command, '--profile', str(profile), '--output', str(root / command)]
                if command == 'stages':
                    argv += ['--config', str(config)]
                self.assertEqual(main(argv), 0)
            self.assertEqual(main(['top', '--input', str(root / 'stages'), '--output', str(root / 'top')]), 0)
            with (root / 'top' / 'attention_top20.csv').open(encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual({row['layer_type'] for row in rows}, {'SWA'})
            self.assertEqual(sum(Decimal(row['total_duration_us']) for row in rows), 3)
            metadata = json.loads((root / 'stages' / 'analysis_metadata.json').read_text())
            self.assertEqual(metadata['kernels_in_windows'], 7)

    def test_invalid_metric_does_not_poison_mean(self):
        result = performance_summary([{'aic_mac_ratio': '0.8'}, {'aic_mac_ratio': '2'}, {'aic_mac_ratio': '-1'}, {'aic_mac_ratio': 'NaN'}])
        self.assertEqual(result['aic_mac_ratio_mean'], Decimal('0.8'))
        self.assertEqual(result['aic_mac_ratio_valid_count'], 1)
        self.assertEqual(result['aic_pressure_hint'], 'bound:mac')

    def test_reject_ambiguous_sampling_thread(self):
        events = [dict(ph='X', name='model_runner_v1.py(1): execute_model', ts=0, dur=1, pid=1, tid=1),
                  dict(ph='X', name='model_runner_v1.py(1): sample_tokens', ts=1, dur=1, pid=1, tid=3),
                  dict(ph='X', name='gpu_model_runner.py(1): get_output', ts=2, dur=1, pid=1, tid=2)]
        with self.assertRaisesRegex(ValueError, 'Sampling'):
            build_windows(events)

    def test_invalid_input_and_output_safety(self):
        with scratch_directory() as folder, redirect_stderr(io.StringIO()):
            root = Path(folder)
            profile, _ = self.make_profile(root)
            original = (profile / 'trace_view.json').read_bytes()
            for output in (profile, profile / 'nested', root):
                with self.assertRaises(SystemExit) as raised:
                    main(['communication', '--profile', str(profile), '--output', str(output)])
                self.assertEqual(raised.exception.code, 2)
            self.assertEqual((profile / 'trace_view.json').read_bytes(), original)
            trace = root / 'bad.json'
            for payload in ({}, [], {'traceEvents': [3]}, [{'ph': 'X'}],
                            [dict(ph='X', name='x', ts=0, dur=-1, pid=1, tid=1)]):
                trace.write_text(json.dumps(payload), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_trace(trace)
            bad_csv = root / 'bad.csv'
            bad_csv.write_text('Name\nx\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'missing kernel columns'):
                read_kernels(bad_csv)
