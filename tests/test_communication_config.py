import csv
import io
import json
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path

from profiling_analyze.__main__ import main
from profiling_analyze.communication import classify, partition
from profiling_analyze.communication_rules import CATEGORIES, COLLECTIVE, load_config
from tests.support import scratch_directory


def data(**kwargs):
    return dict(schema_version=1, base_profile='ascend_default', **kwargs)


def rule(rule_id='custom', category='device_collective', domain='device', op='exact', value='Custom'):
    return dict(id=rule_id, category=category, domain=domain, match=dict(op=op, value=value))


def event(name, device=True, core=True, **kwargs):
    args = {'Physic Stream Id': 1} if device else {}
    if core:
        args['Task Type'] = 'AI_CORE'
    return dict(name=name, args=args, **kwargs)


def legacy_classify(value):
    name = value.get('name', '')
    lowered = name.lower()
    if 'Physic Stream Id' in value.get('args', {}):
        if 'moedistribute' in lowered and any(part in lowered for part in ('dispatch', 'combine')):
            return 'fused_communication'
        if COLLECTIVE.search(name) or re.fullmatch(r'(?:broadcast|send|recv|receive)(?:_\d+)?', lowered):
            return 'device_collective'
        if 'memcpy' in lowered:
            return 'device_copy_unknown'
        if any(core in str(value.get('args', {}).get('Task Type', '')) for core in ('AI_CORE', 'AI_VECTOR', 'MIX_A', 'AIC', 'AIV')):
            return 'compute'
    if lowered.startswith('gloo:'):
        return 'host_gloo'
    if value.get('cat') in ('python_function', 'cpu_op') and (COLLECTIVE.search(name) or re.search(r': (?:broadcast|send|recv)$', name)):
        return 'host_collective_candidate'
    return None


class RuleTests(unittest.TestCase):
    def test_default_classification_matches_original(self):
        names = ['MoeDistributeDispatchV3', 'MoeDistributeCombineV3', 'MoeDistribute\nDispatch',
                 'HcomAllGather', 'all_reduce', 'reduce-scatter', 'AllToAllV', 'MEMCPY_ASYNC',
                 'Broadcast', 'Send_12', 'Receive', 'SEND\n', 'gloo:barrier', 'GLOO:all_reduce',
                 'x: broadcast', 'x: SEND', 'Matmul', 'aclnnInplaceCopy_BroadcastToAiCore_BroadcastTo',
                 'moedİstributeDispatch', 'receİve', '']
        for name in names:
            for device in (True, False):
                for core in (True, False):
                    for cat in ('cpu_op', 'python_function', 'kernel', None):
                        value = event(name, device, core, cat=cat)
                        with self.subTest(name=name, device=device, core=core, cat=cat):
                            self.assertEqual(classify(value), legacy_classify(value))

    def test_matching_priority_domains_and_exclusion(self):
        config = load_config(data(rules=[rule('first', 'device_copy_unknown', value='HcomAllGather'),
                                        rule('second', op='prefix', value='Hcom'),
                                        rule('third', op='regex', value=r'^Custom\d+$'),
                                        rule('host', domain='host', value='HostCustom')]))
        match = config.match(event('HcomAllGather'))
        self.assertEqual((match.category, match.matched_rule_id, match.rule_source, match.exclusion_reason),
                         ('device_copy_unknown', 'first', 'user', 'category_not_included'))
        self.assertEqual(config.match(event('HcomOther')).matched_rule_id, 'second')
        self.assertEqual(config.match(event('Custom123')).matched_rule_id, 'third')
        self.assertEqual(classify(event('Custom123', device=False), config), None)
        self.assertEqual(config.match(event('HostCustom', device=False)).matched_rule_id, 'host')
        self.assertEqual(classify(event('HostCustom'), config), 'compute')
        self.assertEqual(classify(event('custom123'), config), 'compute')
        self.assertEqual(config.match(event('Matmul')).rule_source, 'fallback')
        reverse = load_config(data(rules=[rule('broad', op='prefix', value='Hcom'), rule('narrow', 'device_copy_unknown', value='HcomAllGather')]))
        self.assertEqual(reverse.match(event('HcomAllGather')).matched_rule_id, 'broad')
        disabled = load_config(data(disable_rules=['builtin.collective']))
        self.assertEqual(classify(event('HcomAllGather'), disabled), 'compute')
        self.assertEqual(classify(event('gloo:barrier', device=False), load_config(data(disable_rules=['builtin.gloo']))), None)

    def test_hash_is_canonical_and_snapshot_is_independent(self):
        first = load_config(data())
        second = load_config(data(rules=[], disable_rules=[], include_categories=list(reversed(CATEGORIES[:3]))))
        self.assertEqual(first.config_hash, second.config_hash)
        self.assertEqual(len(first.config_hash), 64)
        snapshot = first.snapshot
        snapshot['builtin_rules'].clear()
        self.assertTrue(first.snapshot['builtin_rules'])
        custom = [rule('one'), rule('two', op='prefix')]
        self.assertNotEqual(load_config(data(rules=custom)).config_hash, load_config(data(rules=custom[::-1])).config_hash)
        self.assertNotEqual(first.config_hash, load_config(data(include_categories=[])).config_hash)

    def test_invalid_configs_are_rejected(self):
        invalid = [None, [], {}, data(schema=1), {'schema_version': True, 'base_profile': 'ascend_default'},
                   {'schema_version': 2, 'base_profile': 'ascend_default'},
                   {'schema_version': 1.0, 'base_profile': 'ascend_default'},
                   {'schema_version': 1, 'base_profile': 'other'}, data(include_categories=['compute']),
                   data(include_categories='host_gloo'), data(include_categories=['host_gloo'] * 2),
                   data(disable_rules=['unknown']), data(disable_rules=['builtin.gloo'] * 2),
                   data(disable_rules='builtin.gloo'), data(rules={}), data(rules=[rule(), rule()]),
                   data(rules=[rule('builtin.gloo')]), data(rules=[rule('builtin.compute')]),
                   data(rules=[rule('')]), data(rules=[rule(category='unknown')]),
                   data(rules=[rule(domain='any')]), data(rules=[rule(op='contains')]),
                   data(rules=[rule(op='regex', value='[')]), data(rules=[rule(value='')]),
                   data(rules=[rule(value=42)]), data(rules=[dict(rule(), extra=True)]),
                   data(rules=[dict(rule(), match={'op': 'exact', 'value': 'x', 'flags': 'i'})]),
                   data(rules=[dict(rule(), match={'value': 'x'})]), data(rules=[42])]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                # None is the public default, but explicit JSON null is invalid.
                from profiling_analyze.communication_rules import CommunicationConfig
                CommunicationConfig(value)

    def test_partition_conservation_for_every_category_subset(self):
        records = [dict(start=5 * index, end=30 + 5 * index, category=category) for index, category in enumerate(CATEGORIES)]
        records.append(dict(start=10, end=45, category='compute'))
        for mask in range(1 << len(CATEGORIES)):
            included = [category for index, category in enumerate(CATEGORIES) if mask & (1 << index)]
            totals, _ = partition(records, [(0, 40), (20, 60)], load_config(data(include_categories=included)))
            expected = dict.fromkeys(('communication_sum', 'communication_union', 'communication_concurrent', 'overlap', 'communication_only', 'compute_only', 'other', 'nonfused_observed_union'), 0)
            for point in range(60):
                active = [record['category'] for record in records if record['start'] <= point < record['end']]
                comm = sum(category in included for category in active)
                compute = 'compute' in active
                expected['communication_sum'] += comm
                expected['communication_union'] += bool(comm)
                expected['communication_concurrent'] += comm > 1
                expected['nonfused_observed_union'] += any(category in included and category != 'fused_communication' for category in active)
                expected['overlap' if comm and compute else 'communication_only' if comm else 'compute_only' if compute else 'other'] += 1
            for key, value in expected.items():
                self.assertEqual(totals[key], value, (mask, key))
            self.assertEqual(sum(totals[state] for state in ('communication_only', 'overlap', 'compute_only', 'other')), totals['window'])


class ConfigPipelineTests(unittest.TestCase):
    def make_profile(self, root):
        profile = root / 'input'
        profile.mkdir()
        events = [dict(ph='X', name='model_runner_v1.py(1): execute_model', ts=0, dur=1, pid=1, tid=1),
                  dict(ph='X', name='model_runner_v1.py(1): sample_tokens', ts=1, dur=1, pid=1, tid=1),
                  dict(ph='X', name='gpu_model_runner.py(1): get_output', ts=99, dur=1, pid=1, tid=2)]
        for name, start, end, device in [('HcomAllGather', 10, 30, True), ('MoeDistributeDispatch', 20, 40, True),
                                          ('gloo:barrier', 50, 70, False), ('Matmul', 25, 60, True),
                                          ('MEMCPY', 75, 85, True), ('all_reduce', 80, 90, False)]:
            events.append(event(name, device=device, ph='X', ts=start, dur=end-start, pid=1, tid=3, cat='cpu_op'))
        events.append(deepcopy(events[3]))
        events.extend(event('unknown' + str(index), device=False, ph='X', ts=10, dur=1, pid=1, tid=5) for index in range(150))
        events.append(event('zero', device=False, ph='X', ts=10, dur=0, pid=1, tid=5))
        (profile / 'trace_view.json').write_text(json.dumps(events), encoding='utf-8')
        return profile

    def run_cli(self, profile, output, config=None):
        argv = ['communication', '--profile', str(profile), '--output', str(output)]
        if config:
            argv += ['--communication-config', str(config)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 0)
        with (output / 'communication_summary.csv').open(encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
        with (output / 'communication_details.csv').open(encoding='utf-8-sig') as handle:
            details = list(csv.DictReader(handle))
        return rows, details, json.loads((output / 'communication_metadata.json').read_text(encoding='utf-8'))

    def test_default_and_excluded_gloo_end_to_end(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile = self.make_profile(root)
            rows, details, metadata = self.run_cli(profile, root / 'default')
            expected = {'communication_sum_us': 60, 'communication_union_us': 50, 'communication_concurrent_us': 10,
                        'overlap_us': 25, 'communication_only_us': 25, 'compute_only_us': 10, 'other_us': 40,
                        'nonfused_observed_union_us': 40, 'window_us': 100}
            for row in rows:
                for key, value in expected.items():
                    self.assertEqual(float(row[key]), value)
            self.assertEqual(len(details), 5)
            self.assertEqual(metadata['rule_hit_counts']['builtin.collective'], 2)
            self.assertEqual(metadata['event_counts']['device_collective'], 1)
            self.assertEqual(metadata['unclassified_event_count'], 153)
            self.assertEqual(len(metadata['unclassified_name_summary']), 100)
            self.assertEqual(metadata['unclassified_name_summary_overflow_events'], 53)
            config = root / 'config.json'
            config.write_text(json.dumps(data(include_categories=['device_collective', 'fused_communication'])), encoding='utf-8')
            rows, details, metadata = self.run_cli(profile, root / 'excluded', config)
            self.assertEqual(float(rows[0]['communication_union_us']), 30)
            self.assertEqual(float(rows[0]['overlap_us']), 15)
            self.assertEqual(float(rows[0]['compute_only_us']), 20)
            self.assertEqual(float(rows[0]['host_gloo_union_us']), 20)
            gloo = next(row for row in details if row['category'] == 'host_gloo')
            self.assertEqual((gloo['included_in_related'], gloo['matched_rule_id'], gloo['rule_source'], gloo['exclusion_reason']),
                             ('False', 'builtin.gloo', 'builtin', 'category_not_included'))
            report = (root / 'excluded' / 'communication_report.html').read_text(encoding='utf-8')
            self.assertIn('主机 Gloo 通信（不计入通信相关总计）', report)
            self.assertIn('排除类别：host_gloo', report)
            self.assertNotIn('通信相关区间包含设备通信、通算融合算子和主机 Gloo', report)
            self.assertIn(metadata['config_hash'], report)
            self.assertIn('其余时间：轮内起点 +60.000 微秒，耗时 10.000 微秒', report)

    def test_custom_rules_cli_and_empty_details(self):
        with scratch_directory() as folder:
            root = Path(folder)
            profile = self.make_profile(root)
            config_path = root / 'custom.json'
            config_path.write_text(json.dumps(data(include_categories=['host_collective_candidate'], rules=[
                rule('exact', 'host_collective_candidate', value='HcomAllGather'),
                rule('prefix', 'host_collective_candidate', op='prefix', value='MoeDistribute'),
                rule('regex', 'host_collective_candidate', domain='host', op='regex', value='^gloo:')
            ])), encoding='utf-8')
            rows, details, metadata = self.run_cli(profile, root / 'custom', config_path)
            self.assertEqual(float(rows[0]['communication_union_us']), 60)
            self.assertEqual(metadata['rule_hit_counts']['exact'], 2)
            self.assertEqual(metadata['rule_hit_counts']['prefix'], 1)
            self.assertEqual(metadata['rule_hit_counts']['regex'], 1)
            self.assertEqual(metadata['rule_hit_counts']['builtin.collective'], 0)
            self.assertEqual({row['matched_rule_id'] for row in details if row['rule_source'] == 'user'}, {'exact', 'prefix', 'regex'})
            raw = json.loads((profile / 'trace_view.json').read_text())[:3]
            (profile / 'trace_view.json').write_text(json.dumps(raw), encoding='utf-8')
            _, details, _ = self.run_cli(profile, root / 'empty')
            self.assertEqual(details, [])
            header = (root / 'empty' / 'communication_details.csv').read_text(encoding='utf-8-sig')
            self.assertIn('matched_rule_id,rule_source,exclusion_reason', header)

    def test_invalid_file_cli_never_falls_back(self):
        with scratch_directory() as folder, redirect_stderr(io.StringIO()):
            root = Path(folder)
            profile = self.make_profile(root)
            config = root / 'bad.json'
            for text in ('{', 'null', '{"schema_version":1,"schema_version":1,"base_profile":"ascend_default"}', json.dumps(data(disable_rules=['nope']))):
                config.write_text(text, encoding='utf-8')
                with self.assertRaises(SystemExit) as raised:
                    main(['communication', '--profile', str(profile), '--output', str(root / 'out'), '--communication-config', str(config)])
                self.assertEqual(raised.exception.code, 2)
                self.assertFalse((root / 'out').exists())
            config.unlink()
            with self.assertRaises(SystemExit) as raised:
                main(['communication', '--profile', str(profile), '--output', str(root / 'out'), '--communication-config', str(config)])
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse((root / 'out').exists())
