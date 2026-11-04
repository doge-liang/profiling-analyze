import copy
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from profiling_analyze.rank_overview import build_rank_overview, refresh_rank_overview
from profiling_analyze.workload_html import _JS, _prepare
from tests.support import scratch_directory


def report(rank, durations):
    ids = [f'{rank}:execute:{i:03}' for i in range(len(durations))]
    return dict(schema_version=1, metadata=dict(rank_id=rank, trace_digest=rank+'-digest',
                config_hash='same', first_step_id=ids[0]), steps=[dict(step_id=sid) for sid in ids],
                views=[dict(selection=sid, scope=scope, metrics=dict(duration_ns=dict(value=ns, unit='ns')))
                       for sid, ns in zip(ids, durations) for scope in ('model', 'main', 'draft')])


class RankOverviewTests(unittest.TestCase):
    def inputs(self):
        reports = {'card0': report('a', [900, 10, 20]), 'card1': report('b', [800, 30, 40])}
        mapping = dict(evidence='fixture common iteration IDs', groups=[dict(step_id=f'a:execute:{i:03}',
                       rank_steps={rank: f'{namespace}:execute:{i:03}' for rank, namespace in [('card0', 'a'), ('card1', 'b')]})
                       for i in range(3)])
        return reports, mapping

    def test_evidence_mapping_and_source_preservation(self):
        reports, mapping = self.inputs()
        before = copy.deepcopy(reports)
        result = build_rank_overview(reports, mapping, 'card0')
        self.assertEqual(reports, before)
        self.assertTrue(result['aligned_steps'][0]['excluded_from_overview'])
        self.assertFalse(result['aligned_steps'][1]['excluded_from_overview'])
        self.assertEqual(result['sources'][1]['local_namespace'], 'b')
        self.assertEqual(result['samples'][3]['metrics']['busy_ns'], None)
        reports['card0']['rank_overview'] = result
        self.assertEqual(_prepare(reports['card0'])['rank_overview'], result)

    def test_no_implicit_alignment_duplicate_join_or_mixed_rules(self):
        for kind in ('evidence', 'reuse', 'unknown', 'reference', 'rules', 'nonfinite', 'same_trace'):
            with self.subTest(kind=kind):
                reports, mapping = self.inputs()
                if kind == 'evidence': mapping['evidence'] = ''
                if kind == 'reuse': mapping['groups'][2]['rank_steps']['card1'] = 'b:execute:001'
                if kind == 'unknown': mapping['groups'][2]['rank_steps']['card1'] = 'b:execute:999'
                if kind == 'reference': mapping['groups'][2]['rank_steps']['card0'] = 'a:execute:001'
                if kind == 'rules': reports['card1']['metadata']['config_hash'] = 'different'
                if kind == 'nonfinite': reports['card1']['views'][0]['metrics']['duration_ns']['value'] = float('nan')
                if kind == 'same_trace': reports['card1']['metadata']['trace_digest'] = reports['card0']['metadata']['trace_digest']
                with self.assertRaises(ValueError):
                    build_rank_overview(reports, mapping, 'card0')

    def test_refresh_preserves_reference_metrics_and_embeds_join(self):
        from tests.test_workload_html import payload
        reports, mapping = self.inputs()
        with scratch_directory() as directory:
            directory = Path(directory)
            target = directory / 'report_data.json'
            target.write_text(json.dumps(reports['card0']), encoding='utf-8')
            result = refresh_rank_overview(directory, reports, mapping, 'card0')
            updated = json.loads(target.read_text(encoding='utf-8'))
            self.assertEqual(updated['views'], reports['card0']['views'])
            self.assertEqual(updated['rank_overview'], result)
            html = (directory / 'workload_report.html').read_text(encoding='utf-8')
            self.assertEqual(payload(html)['rank_overview'], result)
            self.assertFalse(list(directory.glob('*.new.*')))

    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
    def test_actual_javascript_aggregates_across_ranks_not_across_steps(self):
        reports, mapping = self.inputs()
        data = reports['card0']
        data['rank_overview'] = build_rank_overview(reports, mapping, 'card0')
        code = re.search(r'^const numeric=.*$', _JS, re.M)[0]
        code += '\n' + _JS[_JS.index('function summarizeRankValues('):_JS.index('function overviewMetricTable(')]
        code += '\nconst D=' + json.dumps(data) + ';\n'
        code += r'''
const assert=require('node:assert/strict');
const obj=x=>x&&typeof x==='object'?x:{};
const array=x=>Array.isArray(x)?x:[];
const value=x=>numeric(x?.value);
const chronological=D.steps,meta=D.metadata,views=D.views,firstId=meta.first_step_id;
const state={scope:'model',selection:'overview'};
const selection={selection:'overview',step_ids:chronological.map(s=>s.step_id)};
let points=rankStepSamples(selection,'duration_ns');
assert.equal(points.length,2,'FIRST excluded');
assert.deepEqual(points.map(p=>[p.mean,p.max,p.min]),[[20,30,10],[30,40,20]]);
let stats=rankTableStatistics(points);
assert.deepEqual([stats.total,stats.mean,stats.max,stats.min,stats.count],[100,50,70,30,2]);
assert.equal(stats.stepMean,25,'Average step duration divides by both complete ranks and selected steps');
// One missing card-step must not be treated as zero or compared as a shorter total.
D.rank_overview.samples.find(s=>s.rank_id==='card1'&&s.step_id==='b:execute:002'&&s.scope==='model').metrics.duration_ns=null;
points=rankStepSamples(selection,'duration_ns');
assert.equal(points[1].mean,20);assert.equal(points[1].count,1);
stats=rankTableStatistics(points);assert.equal(stats.total,30);assert.equal(stats.count,1);
assert.equal(stats.stepMean,15,'An incomplete rank is excluded from both numerator and denominator');
state.selection='a:execute:001';
points=rankStepSamples({selection:state.selection,step_ids:[state.selection]},'duration_ns');
assert.equal(points[0].mean,20,'Single step retains cross-rank variation');
assert.equal(rankTableStatistics(points).max,30);
assert.equal(rankTableStatistics(points).stepMean,20,'Single step averages across ranks');
state.scope='draft';
D.rank_overview.samples.filter(s=>s.scope==='draft').forEach(s=>s.metrics.duration_ns=0);
points=rankStepSamples(selection,'duration_ns');
assert(points.every(p=>p.mean===0&&p.count===2),'Measured zero retained');
points=rankStepSamples(selection,'busy_ns');assert(points.every(p=>p.mean===null&&p.count===0));
assert.equal(rankTableStatistics(points).total,null);
assert.equal(rankTableStatistics(points).stepMean,null);
// A pipeline selection applies even when the toolbar selects one excluded step.
D.rank_overview.selection={selected_step_count:0};
D.rank_overview.aligned_steps.forEach(g=>{g.eligible=false;g.alignment_status='inferred';});
assert.deepEqual(rankStepSamples({selection:state.selection,step_ids:[state.selection]},'duration_ns'),[]);
assert.deepEqual(rankStepSamples(selection,'duration_ns'),[]);
assert.equal(rankTableStatistics([]).stepMean,null,'Empty selection must not divide by zero');
delete D.rank_overview;state.scope='model';state.selection='overview';
points=rankStepSamples(selection,'duration_ns');
assert.equal(rankOverviewData().status,'single_rank');
assert.deepEqual(points.map(p=>p.mean),[10,20]);
assert.equal(rankTableStatistics(points).mean,30,'Single-card cumulative total, not time mean');
assert.equal(rankTableStatistics(points).stepMean,15,'Single-card step average excludes FIRST');
console.log('passed');
'''
        run = subprocess.run([shutil.which('node')], input=code, text=True, encoding='utf-8', capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
