import copy
import unittest
from profiling_analyze.diagnostics import diagnose
from profiling_analyze.variants import variant


class CandidateTests(unittest.TestCase):
    def report(self):
        op=variant(dict(name='MatMul',raw={'Input Shapes':'2,4;4,8','Input Data Types':'FP16','Input Formats':'ND'}))
        return dict(schema_version=1,metadata=dict(rank_id='a'),views=[dict(selection='overview',scope='model',
            step_ids=['a1'],metrics=dict(duration_ns=dict(value=100,unit='ns',evidence='span'),
            gap_ns=dict(value=30,unit='ns',status='partial',evidence='gap')))],
            rank_overview=dict(reference_rank='a',selection={},aligned_steps=[
                dict(step_id='a1',rank_steps={'a':'a1','b':'b1'},excluded_from_overview=False)]),
            rank_operators=dict(rank_ids=['a','b'],samples=[
                dict(rank_id=rank,step_id=sid,scope='model',complete=True,
                     operators=[dict(op,count=4,duration_ns=duration)])
                for rank,sid,duration in [('a','a1',40),('b','b1',80)]]))

    def test_candidates_have_alternatives_evidence_and_no_root_cause_claim(self):
        report=self.report();before=copy.deepcopy(report)
        result=diagnose(report)
        self.assertEqual({r['rule_id'] for r in result['candidates']},{'member_gap','variant_duration_skew'})
        for row in result['candidates']:
            self.assertEqual(row['status'],'candidate_not_root_cause')
            self.assertTrue(row['evidence']);self.assertTrue(row['missing_evidence'])
            self.assertTrue(row['alternative_explanations']);self.assertTrue(row['next_validation'])
        self.assertEqual(report,before)
        self.assertEqual(diagnose(report,gap_ratio=0.5,rank_ratio=3)['candidate_count'],0)

    def test_load_skew_is_not_mislabeled_as_slow_execution(self):
        report=self.report()
        report['rank_operators']['samples'][1]['operators'][0]['count']=8
        result=diagnose(report)
        self.assertIn('variant_call_skew',{r['rule_id'] for r in result['candidates']})
        self.assertNotIn('variant_duration_skew',{r['rule_id'] for r in result['candidates']})
        report['rank_operators']['samples'][1]['complete']=False
        result=diagnose(report)
        self.assertEqual(result['candidate_count'],1)
        self.assertIn('fewer_than_two_complete_ranks',{r['reason'] for r in result['unavailable_rules']})

    def test_missing_signatures_metrics_and_limits_are_explicit(self):
        report=self.report()
        report['views'][0]['metrics']['gap_ns']['value']=None
        for sample in report['rank_operators']['samples']:sample['operators'][0]['input_shapes']=''
        result=diagnose(report)
        self.assertEqual(result['candidate_count'],0)
        self.assertEqual(result['unavailable_rule_count'],2)
        result=diagnose(self.report(),limit=1)
        self.assertEqual(len(result['candidates']),1);self.assertTrue(result['truncated'])
        with self.assertRaises(ValueError):diagnose(self.report(),rank_ratio=1)
