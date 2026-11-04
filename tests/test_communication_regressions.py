from profiling_analyze.communication import *
from tests.support import scratch_directory
import unittest
import io
from contextlib import redirect_stdout

def run_regressions():
    records = [dict(start=10, end=30, category='device_collective'), dict(start=20, end=40, category='fused_communication'), dict(start=25, end=50, category='compute')]
    totals, segments = partition(records, [(0, 100)])
    assert totals['communication_sum'] == 40
    assert totals['communication_union'] == 30
    assert totals['communication_concurrent'] == 10
    assert totals['overlap'] == 15
    assert totals['communication_only'] == 15
    assert totals['compute_only'] == 10
    assert totals['other'] == 60
    totals, segments = partition(records, [(0, 35), (20, 60)])
    assert totals['window'] == 60 and totals['communication_union'] == 30
    totals, segments = partition(records, [(15, 25)])
    assert totals['communication_sum'] == 15 and totals['communication_union'] == 10
    assert classify(dict(name='aclnnInplaceCopy_BroadcastToAiCore_BroadcastTo', args={'Physic Stream Id': 1})) is None
    assert classify(dict(name='HcomAllGather', args={'Physic Stream Id': 1})) == 'device_collective'
    assert classify(dict(name='all_to_all_single', cat='cpu_op')) == 'host_collective_candidate'
    assert classify(dict(name='gloo:all_reduce', cat='cpu_op')) == 'host_gloo'
    assert classify(dict(name='HcomAllToAllV', args={'Physic Stream Id': 1})) == 'device_collective'
    assert classify(dict(name='HcomReduceScatter', args={'Physic Stream Id': 1})) == 'device_collective'
    assert classify(dict(name='Send', args={'Physic Stream Id': 1})) == 'device_collective'
    assert classify(dict(name='MEMCPY_ASYNC', args={'Physic Stream Id': 1})) == 'device_copy_unknown'
    assert classify(dict(name='MoeDistributeDispatchV3', args={'Physic Stream Id': 1})) == 'fused_communication'
    events = [dict(ph='X', name='model_runner_v1.py(1): execute_model', ts=0, dur=10, pid=1, tid=1), dict(ph='X', name='model_runner_v1.py(2): sample_tokens', ts=10, dur=10, pid=1, tid=1), dict(ph='X', name='gpu_model_runner.py(3): get_output', ts=25, dur=5, pid=1, tid=2)]
    assert build_windows(events) == [(0, 30000)]
    try:
        build_windows(events[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('Missing output must reject round pairing')
    print('Communication interval and classification tests passed')


class OriginalRegressionTests(unittest.TestCase):
    def test_existing_scenarios(self):
        with redirect_stdout(io.StringIO()):
            run_regressions()
