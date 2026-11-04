import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from profiling_analyze.__main__ import main
from profiling_analyze.rank_timing import build_timing_report
from profiling_analyze.rank_overview import build_rank_overview
from profiling_analyze.step_alignment import align_steps, extract_step_records
from profiling_analyze.step_selection import select_steps
from tests.support import scratch_directory
from tests.test_workload_data import fixture, digest
from tests import test_workload_data
from tests.test_rank_overview import report


def record(rank, ids, times=None, keys=True):
    times = times or list(range(len(ids)))
    return dict(control_events=[], steps=[dict(step_id=f'{rank}:{i}', source_event_id=f'{rank}:event:{i}',
        host_start_ns=t*1000, host_end_ns=t*1000+100, host_output_end_ns=t*1000+200,
        is_first=i == 0, model_available=True,
        match_keys=[dict(key=str(key), source_event_id=f'{rank}:event:{i}')] if keys else [],
        anchors=[dict(function='sync', start_ns=t*1000+10, end_ns=t*1000+50, source_event_id=f'{rank}:event:{i}')])
        for i, (key, t) in enumerate(zip(ids, times))])


class StepAlignmentTests(unittest.TestCase):
    def test_confirmed_first_35_steps_ignore_time_window_and_preserve_unreviewed_tail(self):
        records = {str(r): record(str(r), list(range(35 if r < 3 else 45)),
                                  [i * 100000 for i in range(35 if r < 3 else 45)], keys=False)
                   for r in range(8)}
        records['7']['steps'][27]['anchors'][0]['end_ns'] += 16_500_000
        records['0']['steps'][28]['anchors'][0]['end_ns'] += 22_140_000
        mapping = dict(schema_version=1, source='user_confirmation',
                       description='User confirms first 35 local steps correspond in order',
                       groups=[dict(rank_steps={r: f'{r}:{i}' for r in records}) for i in range(35)])
        original = copy.deepcopy(records)
        for kwargs in ({},):
            aligned = align_steps(records, '0', confirmed_mapping=mapping, **kwargs)
            confirmed = [g for g in aligned['groups'] if g['status'] == 'confirmed']
            self.assertEqual([g['rank_steps'] for g in confirmed], [g['rank_steps'] for g in mapping['groups']])
            self.assertEqual(aligned['status_counts']['confirmed'], 35)
            selected = select_steps(aligned, records)
            self.assertEqual(selected['selected_step_count'], 34)
            self.assertTrue(all(all(int(s.rsplit(':', 1)[1]) < 35 for s in row['rank_steps'].values())
                                for row in selected['rows'] if row['included']))
        self.assertEqual(records, original)
        # No sync anchors or comparable absolute clocks are required for a reviewed map.
        for step in records['7']['steps']:
            step['anchors'] = []
            for field in ('host_start_ns', 'host_end_ns', 'host_output_end_ns'):
                step[field] += 10**15
        aligned = align_steps(records, '0', confirmed_mapping=mapping)
        self.assertEqual(aligned['status_counts']['confirmed'], 35)
        self.assertEqual(aligned['status_counts']['unmatched'], 50)
        records['0']['control_events'] = [dict(start_ns=records['0']['steps'][34]['host_end_ns'])]
        selected = select_steps(aligned, records)
        self.assertEqual(selected['selected_step_count'], 33)
        self.assertTrue(next(row for row in selected['rows'] if row['rank_steps'].get('0') == '0:27')['included'])
        self.assertTrue(next(row for row in selected['rows'] if row['rank_steps'].get('0') == '0:28')['included'])

    def test_time_window_is_optional_for_confirmation_and_explicit_for_diagnostics(self):
        records = {'a': record('a', [1, 2]), 'b': record('b', [1, 2], [100000, 100001])}
        aligned = align_steps(records, 'a')
        self.assertEqual(aligned['status_counts']['confirmed'], 2)
        self.assertIsNone(aligned['timestamp_tolerance_ns'])
        with self.assertRaisesRegex(ValueError, 'removed'):
            align_steps(records, 'a', timestamp_candidates=True)
        for invalid in (-1, True, '5000000'):
            with self.assertRaises(ValueError):
                align_steps(records, 'a', tolerance_ns=invalid)

    def test_overview_distinguishes_pending_mapping_from_excluded_confirmed_steps(self):
        reports = {'a': report('a', [100]), 'b': report('b', [200])}
        records = {'a': record('a', [1], keys=False), 'b': record('b', [1], keys=False)}
        for rank, rec in records.items():
            rec['steps'][0]['step_id'] = f'{rank}:execute:000'
        aligned = align_steps(records, 'a')
        overview = build_rank_overview(reports, aligned, 'a', select_steps(aligned, records))
        self.assertEqual(overview['status'], 'pending')
        mapping = dict(schema_version=1, source='user_confirmation', description='Confirmed first step',
                       groups=[dict(rank_steps={r: f'{r}:execute:000' for r in records})])
        aligned = align_steps(records, 'a', confirmed_mapping=mapping)
        overview = build_rank_overview(reports, aligned, 'a', select_steps(aligned, records))
        self.assertEqual(overview['status'], 'no_eligible_steps')

    def test_reviewed_mapping_accepts_clock_skew_only_for_confirmed_range(self):
        records = {'a': record('a', [1, 2, 3], keys=False),
                   'b': record('b', [1, 2, 3, 4], [100, 101, 102, 103], keys=False)}
        mapping = dict(schema_version=1, source='user_mindstudio_review', description='first three corresponding steps',
                       groups=[dict(rank_steps={'a': f'a:{i}', 'b': f'b:{i}'}) for i in range(3)])
        before = copy.deepcopy(records)
        result = align_steps(records, 'a', confirmed_mapping=mapping)
        self.assertEqual(result['status_counts']['confirmed'], 3)
        self.assertEqual(result['status_counts']['unmatched'], 1)
        self.assertEqual(select_steps(result, records)['selected_step_count'], 2)
        self.assertEqual(result['mapping_confirmation']['source'], 'user_mindstudio_review')
        self.assertEqual(records, before)
        # Confirmation of correspondence does not override collection boundaries.
        records['a']['control_events'] = [dict(start_ns=2150)]
        self.assertEqual(select_steps(result, records)['selected_step_count'], 1)

    def test_reviewed_mapping_rejects_reuse_unknown_ids_and_preserves_conflicts(self):
        records = {'a': record('a', [1, 2, 3], keys=False), 'b': record('b', [1, 2, 3], keys=False)}
        mapping = dict(schema_version=1, source='review', description='reviewed fixture',
                       groups=[dict(rank_steps={'a': f'a:{i}', 'b': f'b:{i}'}) for i in range(3)])
        for bad in ('reuse', 'unknown', 'missing', 'description'):
            changed = copy.deepcopy(mapping)
            if bad == 'reuse': changed['groups'][1]['rank_steps']['a'] = 'a:0'
            if bad == 'unknown': changed['groups'][1]['rank_steps']['a'] = 'a:999'
            if bad == 'missing': changed['groups'][1]['rank_steps'].pop('b')
            if bad == 'description': changed['description'] = ''
            with self.assertRaises(ValueError): align_steps(records, 'a', confirmed_mapping=changed)
        mapping['groups'][1]['rank_steps']['b'] = 'b:2'
        mapping['groups'][2]['rank_steps']['b'] = 'b:1'
        result = align_steps(records, 'a', confirmed_mapping=mapping)
        self.assertEqual(result['status_counts']['conflict'], 2)
        self.assertEqual(select_steps(result, records)['selected_step_count'], 0)
        # A reviewed mapping cannot silently overwrite contradictory common IDs.
        keyed = {'a': record('a', [1, 2, 3]), 'b': record('b', [1, 2, 3])}
        result = align_steps(keyed, 'a', confirmed_mapping=mapping)
        self.assertEqual(result['status_counts']['conflict'], 1)

    def test_reviewed_mapping_is_bound_to_run_and_trace_digests(self):
        from profiling_analyze.multi_rank import load_confirmed_mapping
        reports = {'a': report('a', [1]), 'b': report('b', [1])}
        mapping = dict(run_id='capture', trace_digests={r:v['metadata']['trace_digest'] for r,v in reports.items()})
        with scratch_directory() as directory:
            path = Path(directory)/'mapping.json'
            path.write_text(json.dumps(mapping))
            self.assertEqual(load_confirmed_mapping(path,reports,'capture'),mapping)
            with self.assertRaises(ValueError): load_confirmed_mapping(path,reports,'other-capture')
            reports['b']['metadata']['trace_digest'] = 'changed'
            with self.assertRaises(ValueError): load_confirmed_mapping(path,reports,'capture')

    def test_missing_middle_step_and_offset_local_ids_do_not_shift_later_matches(self):
        records = {'a': record('a', [10, 11, 12, 13]), 'b': record('b', [9, 10, 12, 13], [-1, 0, 2, 3])}
        result = align_steps(records, 'a')
        matched = [g for g in result['groups'] if len(g['rank_steps']) == 2]
        self.assertEqual([g['rank_steps'] for g in matched], [{'a': 'a:0', 'b': 'b:1'}, {'a': 'a:2', 'b': 'b:2'}, {'a': 'a:3', 'b': 'b:3'}])
        selected = select_steps(result, records)
        self.assertEqual(selected['selected_step_count'], 2)
        self.assertEqual(len(result['groups']), 5)

    def test_duplicate_key_and_nonmonotonic_mapping_are_rejected(self):
        records = {'a': record('a', [10, 11, 11]), 'b': record('b', [10, 11])}
        result = align_steps(records, 'a')
        self.assertEqual(result['status_counts']['conflict'], 1)
        self.assertEqual(select_steps(result, records)['selected_step_count'], 0)
        records = {'a': record('a', [1, 2, 3]), 'b': record('b', [1, 3, 2])}
        result = align_steps(records, 'a')
        self.assertEqual(result['status_counts']['conflict'], 2)

    def test_legacy_endpoint_window_matching_is_removed(self):
        records = {'a': record('a', [1, 2], keys=False), 'b': record('b', [1, 2], keys=False)}
        with self.assertRaisesRegex(ValueError, 'removed'):
            align_steps(records, 'a', tolerance_ns=10, timestamp_candidates=True)

    def test_timestamp_proximity_does_not_align_steps_by_default(self):
        records = {'a': record('a', [1, 2], keys=False), 'b': record('b', [1, 2], keys=False)}
        result = align_steps(records, 'a')
        self.assertEqual(result['status_counts']['unmatched'], 4)
        self.assertEqual(result['status_counts']['inferred'], 0)
        self.assertIsNone(result['timestamp_tolerance_ns'])
        self.assertEqual(result['timestamp_policy'], 'paired_all_reduce_interval_overlap')
        self.assertTrue(all(len(g['rank_steps']) == 1 for g in result['groups']))
        for bad in (1, 'false', None):
            with self.assertRaises(ValueError):
                align_steps(records, 'a', timestamp_candidates=bad)

    def test_reviewed_range_does_not_extend_to_simultaneous_unreviewed_tail(self):
        records = {'a': record('a', [1, 2, 3], keys=False), 'b': record('b', [1, 2, 3], keys=False)}
        mapping = dict(schema_version=1, source='user_review', description='first two steps only',
                       groups=[dict(rank_steps={'a': f'a:{i}', 'b': f'b:{i}'}) for i in range(2)])
        result = align_steps(records, 'a', confirmed_mapping=mapping)
        self.assertEqual(result['status_counts']['confirmed'], 2)
        self.assertEqual(result['status_counts']['unmatched'], 2)
        self.assertEqual(result['status_counts']['inferred'], 0)
        self.assertEqual(select_steps(result, records)['selected_step_count'], 1)

    def test_teardown_uses_whole_host_output_boundary_and_requires_clock_validation(self):
        records = {'a': record('a', [1, 2, 3]), 'b': record('b', [1, 2, 3])}
        records['a']['control_events'] = [dict(start_ns=2150)]
        result = align_steps(records, 'a')
        selected = select_steps(result, records)
        self.assertEqual(selected['selected_step_count'], 1)
        self.assertIn('collection_teardown:a', selected['rows'][-1]['exclusion_reasons'])
        with self.assertRaises(ValueError):
            select_steps(result, records, common_stop_ns=1100)
        self.assertEqual(select_steps(result, records, common_stop_ns=1100, clock_validated=True)['selected_step_count'], 0)
        records['b']['steps'][1]['host_output_end_ns'] = None
        self.assertEqual(select_steps(result, records)['selected_step_count'], 0)

    def test_explicit_teardown_exception_is_scoped_and_preserves_other_exclusions(self):
        records = {'a': record('a', [1, 2, 3, 4]), 'b': record('b', [1, 2, 3, 4])}
        records['a']['control_events'] = [dict(start_ns=2150)]
        result = align_steps(records, 'a')
        original = copy.deepcopy(records)
        selected = select_steps(result, records, include_collection_teardown_steps=['a:2'])
        self.assertEqual(selected['selected_step_count'], 2)
        rows = {r['reference_step_id']: r for r in selected['rows']}
        self.assertTrue(rows['a:2']['included'])
        self.assertEqual(rows['a:2']['waived_exclusion_reasons'], ['collection_teardown:a'])
        self.assertFalse(rows['a:3']['included'])
        self.assertFalse(rows['a:0']['included'])
        self.assertEqual(records, original)
        records['b']['steps'][2]['host_output_end_ns'] = None
        selected = select_steps(result, records, include_collection_teardown_steps=['a:0', 'a:2'])
        self.assertEqual(selected['selected_step_count'], 1)
        self.assertIn('missing_output_boundary:b', selected['rows'][2]['exclusion_reasons'])
        for invalid in ('a:2', ['missing'], ['a:2', 'a:2'], [None]):
            with self.assertRaises(ValueError):
                select_steps(result, records, include_collection_teardown_steps=invalid)

    def test_source_call_chain_and_global_field_extraction(self):
        events, model, kernels, add = fixture()
        for i in range(2):
            events[i].update(cat='python_function', args={'Python id': i+1, 'Python parent id': 0, 'iteration': i+10})
        add('main', 1, 2)
        add('draft', 4, 2, scope='draft')
        add('main', 101, 2, step=1)
        events.append(dict(ph='X', cat='python_function', name='x.py(1): _sync_metadata_across_dp', ts=103, dur=1, pid=1, tid=1,
                           args={'Python id': 3, 'Python parent id': 2}))
        digest(events, model)
        timing = build_timing_report(events, model)
        records = extract_step_records(events, model, timing,
                    field_contract=dict(kind='global_step', namespace='test-run', description='fixture iteration contract', field='iteration'))
        self.assertEqual(len(records['steps'][1]['anchors']), 1)
        self.assertEqual(records['steps'][1]['match_keys'][0]['fields'], {'iteration': 11})
        events[-1]['args']['Python parent id'] = 999
        records = extract_step_records(events, model, timing)
        self.assertEqual(len(records['steps'][1]['anchors']), 0)
        self.assertEqual(len(records['unresolved_sync_calls']), 1)

    def test_timing_snapshot_matches_existing_workload_math(self):
        events, model, kernels, add = fixture()
        add('main 1', 0, 4)
        add('main 2', 2, 4, stream=6)
        add('MoeDistributeDispatchV3', 10, 3, scope='draft')
        add('main 3', 101, 5, step=1)
        add('draft 2', 109, 2, step=1, scope='draft')
        original = test_workload_data.WorkloadDataTests().build(events, model, kernels)
        timing = build_timing_report(events, model)
        old = {(v['selection'], v['scope']): v for v in original['views']}
        for view in timing['views']:
            for metric, value in view['metrics'].items():
                self.assertEqual(value['value'], old[(view['selection'], view['scope'])]['metrics'][metric]['value'],
                                 (view['selection'], view['scope'], metric))

    def test_collective_keys_include_group_and_epoch_and_reject_placeholder_sequence(self):
        events, model, kernels, add = fixture()
        events[0].update(cat='python_function', args={'Python id': 1, 'Python parent id': 0})
        add('main', 1, 2)
        events.append(dict(ph='X', cat='python_function', name='x.py(1): _sync_metadata_across_dp', ts=3, dur=1, pid=1, tid=1,
                           args={'Python id': 3, 'Python parent id': 1, 'group': 'dp', 'seq': 7, 'epoch': 1}))
        digest(events, model)
        timing = build_timing_report(events, model)
        contract = dict(kind='collective', namespace='run', description='fixture group/sequence contract',
                        group_field='group', sequence_field='seq', epoch_field='epoch')
        def keys():
            return extract_step_records(events, model, timing, field_contract=contract)['steps'][0]['match_keys']
        first = keys()[0]['key']
        events[-1]['args']['group'] = 'ep'
        self.assertNotEqual(keys()[0]['key'], first)
        events[-1]['args']['group'] = 'dp'
        events[-1]['args']['epoch'] = 2
        self.assertNotEqual(keys()[0]['key'], first)
        for value in (-1, '-1', '', ' ', None, True):
            events[-1]['args']['seq'] = value
            self.assertEqual(keys(), [], value)

    def test_renderer_keeps_all_alignment_rows_and_rank_samples(self):
        from profiling_analyze.workload_html import _prepare
        reports = {'a': report('a', list(range(100))), 'b': report('b', list(range(100)))}
        records = {'a': record('a', list(range(100))), 'b': record('b', list(range(100)))}
        for rank, rec in records.items():
            for i, step in enumerate(rec['steps']): step['step_id'] = f'{rank}:execute:{i:03}'
        aligned = align_steps(records, 'a')
        selected = select_steps(aligned, records)
        data = reports['a']
        data['rank_overview'] = build_rank_overview(reports, aligned, 'a', selected)
        prepared = _prepare(data)['rank_overview']
        self.assertEqual(len(prepared['alignment']['groups']), 100)
        self.assertEqual(len(prepared['selection']['rows']), 100)
        self.assertEqual(len(prepared['samples']), 600)
        self.assertEqual(len(prepared['statistics']['model']['duration_ns']['trend']), 99)

    def test_pipeline_statistics_exclude_unconfirmed_even_when_single_step_selected(self):
        reports = {'a': report('a', [100, 10, 20]), 'b': report('b', [200, 30, 40])}
        records = {'a': record('a', [1, 2, 3]), 'b': record('b', [1, 2, 3])}
        for rank, rec in records.items():
            for i, step in enumerate(rec['steps']): step['step_id'] = f'{rank}:execute:{i:03}'
        aligned = align_steps(records, 'a')
        selected = select_steps(aligned, records)
        overview = build_rank_overview(reports, aligned, 'a', selected)
        stats = overview['statistics']['model']['duration_ns']
        self.assertEqual(stats['table'], dict(total=100, mean=50, min=30, max=70, count=2))
        self.assertEqual([p['mean'] for p in stats['trend']], [20, 30])
        broken = copy.deepcopy(selected)
        broken['rows'][0]['included'] = True
        with self.assertRaises(ValueError): build_rank_overview(reports, aligned, 'a', broken)


class MultiRankCLITests(unittest.TestCase):
    def test_manifest_rejects_legacy_endpoint_window_options(self):
        from profiling_analyze.multi_rank import load_manifest
        with scratch_directory() as directory:
            root = Path(directory)
            ranks = []
            for rank in ('0', '1'):
                profile = root / rank
                profile.mkdir()
                (profile / 'trace_view.json').write_text('{}')
                ranks.append(dict(rank_id=rank, profile=str(profile)))
            manifest = dict(schema_version=1, run_id='fixture', ranks=ranks)
            path = root / 'inputs.json'
            path.write_text(json.dumps(manifest))
            self.assertNotIn('sync_tolerance_ns', load_manifest(path, root / 'output'))
            manifest['timestamp_candidates'] = True
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'removed'):
                load_manifest(path, root / 'output')
            manifest['sync_tolerance_ns'] = 25_000_000
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'removed'):
                load_manifest(path, root / 'output')

    def test_raw_cli_is_reproducible_and_keeps_inputs_unchanged(self):
        from tests.test_cli import PipelineTests
        with scratch_directory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            inputs = []
            original = []
            for rank in ('0', '1'):
                folder = root / rank
                folder.mkdir()
                profile, _ = PipelineTests().make_profile(folder)
                data = json.loads((profile/'trace_view.json').read_text())
                data['traceEvents'][0]['pid'] += int(rank)
                (profile/'trace_view.json').write_text(json.dumps(data))
                inputs.append(dict(rank_id=rank, profile=str(profile)))
                original.append((profile/'trace_view.json').read_bytes())
            manifest = root/'input.json'
            manifest.write_text(json.dumps(dict(schema_version=1, run_id='fixture', ranks=inputs)))
            for name in ('out1', 'out2'):
                out = root/name
                self.assertEqual(main(['multi-rank', '--manifest', str(manifest), '--output', str(out)]), 0)
                result = json.loads((out/'validation.json').read_text())
                self.assertTrue(result['passed'])
                self.assertFalse(result['formal_statistics_available'])
                self.assertEqual(result['rank_step_counts'], {'0': 1, '1': 1})
                self.assertTrue(result['reference_details_available'])
                self.assertEqual(result['resource_rank_count'], 2)
                self.assertEqual(result['operator_rank_count'], 2)
                from tests.test_workload_html import payload
                data = json.loads((out/'report_data.json').read_text(encoding='utf-8'))
                reference = json.loads((out/'reference'/'report_data.json').read_text(encoding='utf-8'))
                self.assertEqual(data['views'], reference['views'])
                self.assertEqual(data['hardware'], reference['hardware'])
                self.assertNotEqual(data['metadata'].get('report_kind'), 'multi_rank_timing')
                self.assertEqual(data['assets']['timeline_html'], 'reference/timeline/timeline.html')
                self.assertTrue((out/data['assets']['timeline_html']).is_file())
                embedded = payload((out/'workload_report.html').read_text(encoding='utf-8'))
                self.assertIn('resources', embedded['views'][0])
                self.assertEqual(embedded['rank_resources']['available_rank_ids'], ['0', '1'])
                self.assertEqual(len(embedded['rank_resources']['samples']), 6)
                self.assertTrue((out/'rank_resource_statistics.csv').is_file())
                self.assertEqual(embedded['rank_operators']['available_rank_ids'], ['0','1'])
            for name in ('step_alignment.json', 'step_selection.json', 'rank_overview.json', 'rank_resources.json', 'rank_resource_statistics.csv', 'rank_resource_trends.csv', 'rank_operators.json', 'rank_operator_statistics.csv', 'rank_operator_layer_statistics.csv'):
                self.assertEqual((root/'out1'/name).read_bytes(), (root/'out2'/name).read_bytes())
            snapshots = {rank: json.loads((root/'out1'/'ranks'/rank/'timing_data.json').read_text(encoding='utf-8'))
                         for rank in ('0','1')}
            self.assertEqual(main(['multi-rank','--manifest',str(manifest),'--output',str(root/'out1'),'--resume']),0)
            self.assertTrue(json.loads((root/'out1'/'validation.json').read_text())['resumed_aggregation'])
            self.assertEqual((root/'out1'/'rank_resources.json').read_bytes(),(root/'out2'/'rank_resources.json').read_bytes())
            snapshot=root/'out1'/'ranks'/'0'/'timing_data.json'
            original_snapshot=snapshot.read_bytes();snapshot.write_bytes(original_snapshot+b'\n')
            with self.assertRaises(SystemExit) as failed_resume:
                main(['multi-rank','--manifest',str(manifest),'--output',str(root/'out1'),'--resume'])
            self.assertEqual(failed_resume.exception.code,2)
            snapshot.write_bytes(original_snapshot)
            mapping = dict(schema_version=1,run_id='fixture',source='user_review',description='fixture confirmed correspondence',
                           trace_digests={r:v['metadata']['trace_digest'] for r,v in snapshots.items()},
                           groups=[dict(rank_steps={r:v['steps'][0]['step_id'] for r,v in snapshots.items()})])
            mapping_path = root/'confirmed.json'
            mapping_path.write_text(json.dumps(mapping))
            manifest.write_text(json.dumps(dict(schema_version=1,run_id='fixture',ranks=inputs,alignment_mapping='confirmed.json')))
            self.assertEqual(main(['multi-rank','--manifest',str(manifest),'--output',str(root/'confirmed')]),0)
            aligned = json.loads((root/'confirmed'/'step_alignment.json').read_text(encoding='utf-8'))
            self.assertEqual(aligned['status_counts']['confirmed'],1)
            self.assertEqual(aligned['groups'][0]['match_method'],'reviewed_mapping')
            for item, raw in zip(inputs, original): self.assertEqual((Path(item['profile'])/'trace_view.json').read_bytes(), raw)

    def test_trace_only_inputs_keep_explicit_detail_status(self):
        from tests.test_cli import PipelineTests
        with scratch_directory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            ranks = []
            for rank in ('0', '1'):
                folder = root/rank
                folder.mkdir()
                profile, _ = PipelineTests().make_profile(folder)
                trace = json.loads((profile/'trace_view.json').read_text())
                trace['traceEvents'][0]['pid'] += int(rank)
                (profile/'trace_view.json').write_text(json.dumps(trace))
                (profile/'kernel_details.csv').unlink()
                ranks.append(dict(rank_id=rank, profile=str(profile)))
            manifest = root/'inputs.json'
            manifest.write_text(json.dumps(dict(schema_version=1, run_id='fixture', ranks=ranks)))
            out = root/'output'
            self.assertEqual(main(['multi-rank','--manifest',str(manifest),'--output',str(out)]),0)
            validation = json.loads((out/'validation.json').read_text())
            self.assertFalse(validation['reference_details_available'])
            self.assertFalse((out/'reference').exists())
            self.assertEqual(json.loads((out/'report_data.json').read_text(encoding='utf-8'))['metadata']['report_kind'], 'multi_rank_timing')
            self.assertIn('当前为仅时延报告', (out/'workload_report.html').read_text(encoding='utf-8'))
