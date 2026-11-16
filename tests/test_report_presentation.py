import json
from pathlib import Path
import unittest

from profiling_analyze.report_presentation import capture_sessions, build_presentation, from_report
from profiling_analyze.device_template_report import render_assets
from tests.support import scratch_directory


class ReportPresentationTests(unittest.TestCase):
    def test_report_names_follow_declared_profiling_archive(self):
        stem='10t_e224_dp16_ep16_bs4_s7_api1_decode_1101'
        for case in (dict(profiling_archive='D:/inputs/'+stem+'.tar.gz'),dict(name=stem)):
            named=build_presentation(dict(case=case),[])
            self.assertEqual(named['filename'],stem+'.html')
            self.assertEqual(named['zip_filename'],stem+'.zip')

    def test_shortened_archive_and_fallback_keep_speculative_steps(self):
        stem='large-model-'*12+'_e224_dp16_ep16_bs4_s7_api1_decode_1101'
        named=build_presentation(dict(case=dict(profiling_archive=stem+'.tar.gz')),[])
        self.assertLessEqual(len(named['filename']),64)
        self.assertIn('_s7_',named['filename'])
        fallback=build_presentation(dict(speculation=dict(enabled=True,num_speculative_tokens=9)),[])
        self.assertIn('_S9_',fallback['filename'])

    def metadata(self, root, group, rank, start, end):
        directory = root/group/('rank-'+str(rank))
        host = directory/'PROF_example/host'
        host.mkdir(parents=True)
        (host/'start_info').write_text(json.dumps(dict(collectionDateBegin=start)), encoding='utf-8')
        (host/'end_info').write_text(json.dumps(dict(collectionDateEnd=end)), encoding='utf-8')
        return dict(rank_id=str(rank), input=dict(trace=dict(path=str(directory/'ASCEND_PROFILER_OUTPUT/trace_view.json'))))

    def test_separate_capture_groups_and_all_rank_evidence(self):
        with scratch_directory() as folder:
            root = Path(folder)
            ranks = [self.metadata(root, 'node-one', 0, '2026-04-01 09:00:00.100', '2026-04-01 09:00:09'),
                     self.metadata(root, 'node-one', 2, '2026-04-01 09:00:00.200', '2026-04-01 09:00:10'),
                     self.metadata(root, 'node-two', 8, '2026-04-01 09:01:30', '2026-04-01 09:01:39')]
            sessions, issues = capture_sessions(ranks)
            self.assertEqual(issues, [])
            self.assertEqual(len(sessions), 2)
            self.assertEqual(sessions[0]['rank_label'], '0, 2')
            self.assertEqual(sessions[0]['end'], '2026-04-01 09:00:10')
            self.assertEqual(len(sessions[0]['ranks'][0]['sources']), 2)
            conditions = dict(case=dict(model_name='Example Model',phase='decode'), hardware=dict(name='Ascend 950DT'), speculation=dict(enabled=True, method='next_method'),
                              workload=dict(batch_size=4, batch_scope='per_dp'))
            named = build_presentation(conditions, ranks, sessions)
            self.assertEqual(named['title'], 'Example Model · Decode · BS4（每 DP） · Ascend 950DT · Profiling 2026-04-01 09:00:00 / 2026-04-01 09:01:30')
            self.assertLessEqual(len(named['filename']),64)
            self.assertIn('_dec_BS4_950DT_profiling_260401090000_',named['filename'])
            self.assertEqual(named['zip_filename'], Path(named['filename']).with_suffix('.zip').name)
            self.assertEqual(named, build_presentation(conditions, ranks, sessions))

    def test_missing_time_and_disabled_speculation_are_not_invented(self):
        with scratch_directory() as folder:
            ranks = [dict(rank_id='0', input=dict(trace=dict(path=str(Path(folder)/'missing/ASCEND_PROFILER_OUTPUT/trace_view.json'))))]
            sessions, issues = capture_sessions(ranks)
            self.assertEqual(sessions, [])
            self.assertEqual(len(issues), 1)
            named = build_presentation(dict(speculation=dict(enabled=False, method='dspark')), ranks, sessions, issues)
            self.assertNotIn('DSpark', named['title'])
            self.assertIn('采集时间未提供', named['title'])
            self.assertIn('time-unknown', named['filename'])
            self.assertEqual(named['phase'],'phase-unknown')
            self.assertIn('硬件未确认',named['title'])

    def test_saved_capture_evidence_survives_offline_retemplating_and_case_change(self):
        sessions = [dict(rank_start=0, rank_end=0, start='2025-12-31 23:59:59', end='2026-01-01 00:00:02')]
        report = dict(test_conditions=dict(case=dict(model_name='Updated Model')),
                      ranks=[dict(rank_id='0')], presentation=dict(title='Obsolete title', capture_sessions=sessions))
        named = from_report(report)
        self.assertIn('Updated Model', named['title'])
        self.assertNotIn('Obsolete', named['title'])
        self.assertEqual(named['capture_sessions'], sessions)
        self.assertIn('251231235959', named['filename'])

    def test_automatic_rendering_escapes_title_and_writes_matching_filename(self):
        with scratch_directory() as folder:
            root = Path(folder); (root/'data').mkdir()
            overview = dict(conditions=dict(case=dict(model_name='<Model> / demo')),
                            ranks=[dict(rank_id='0')])
            (root/'data/overview.js').write_text('window.REPORT_DATA='+json.dumps(overview)+';', encoding='utf-8')
            page = render_assets(root)
            named = json.loads((root/'report_presentation.json').read_text(encoding='utf-8'))
            self.assertIn('&lt;Model&gt;', page)
            self.assertEqual(Path(named['filename']).name, named['filename'])
            self.assertFalse(any(c in named['filename'] for c in '<>:"/\\|?*'))
            self.assertEqual((root/named['filename']).read_text(encoding='utf-8'), page)
            self.assertNotIn('__REPORT_PRESENTATION__', (root/'assets/report.js').read_text(encoding='utf-8'))
            self.assertIn('data-value="operator-share"', (root/'assets/report.js').read_text(encoding='utf-8'))
            self.assertNotIn('data-series="operator-share"', (root/'assets/report.js').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
