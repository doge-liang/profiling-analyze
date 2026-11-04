import copy,json,shutil,subprocess,unittest
from profiling_analyze.device_mean_trace import trace_record,summarize_trace,DEFINITIONS,CHILDREN
from profiling_analyze.device_mean_trace_html import MEAN_TRACE_JS
from profiling_analyze.device_overview import period_record
from profiling_analyze.phase_analysis import merge,subtract


def sample(ordinal=1,scale=1,rank='0'):
    origin=1793064212797107387
    def p(stage,intervals,role):return dict(stage=stage,role=role,intervals=[[a*scale,b*scale] for a,b in intervals])
    phases=[p('input_prepare',[(0,4)],'target'),p('target_forward',[(12,22),(24,32)],'target'),
            p('target_graph_aux',[(16,20),(26,36)],'target'),p('target_logits',[(36,38)],'target'),
            p('sampling_verify',[(38,40)],'target'),p('sampling_output',[(42,44)],'target'),
            p('draft_feature_fusion',[(41,43)],'draft'),p('input_prepare',[(40,41),(43,48),(52,54)],'draft'),
            p('draft_context_kv',[(48,50)],'draft'),p('draft_forward',[(54,64),(66,80)],'draft'),
            p('draft_auxiliary',[(56,60),(70,82)],'draft'),p('draft_logits',[(82,85)],'draft'),
            p('draft_markov',[(86,90)],'draft'),p('sampling_verify',[(90,92)],'draft'),p('sampling_output',[(94,95)],'draft')]
    intervals=merge(tuple(i) for phase in phases for i in phase['intervals'])
    gaps=subtract([(0,100*scale)],intervals)
    phases.append(dict(stage='free',role='all',intervals=gaps))
    active=sum(b-a for a,b in intervals)
    c=dict(cycle_id=rank+':device-cycle:'+str(ordinal),ordinal=ordinal,first=ordinal==0,
           start_ns=str(origin),end_ns=str(origin+100*scale),span_ns=100*scale,active_window_ns=active,
           free_ns=100*scale-active,owned_active_ns=active,phases=phases,
           target=dict(start_ns=origin+12*scale,end_ns=origin+32*scale,span_ns=20*scale),
           draft=dict(start_ns=origin+54*scale,end_ns=origin+80*scale,span_ns=26*scale))
    return c,period_record(rank,c)


class MeanTraceTests(unittest.TestCase):
    def test_mean_mask_layout_preserves_duration_stage_unions_overlap_and_free(self):
        records=[sample(1,1)[1],sample(2,2,'8')[1]]
        trace=summarize_trace(records)
        self.assertTrue(trace['available']);self.assertEqual(trace['duration_ns'],150)
        for key in ('target','draft','sampling','input','free','other'):
            self.assertAlmostEqual(trace['totals'][key],sum(r['metrics'][key] for r in records)/2)
        self.assertAlmostEqual(trace['overlap_ns'],sum(r['metrics']['overlap'] for r in records)/2)
        self.assertAlmostEqual(sum(s['duration_ns'] for s in trace['segments'] if s['mask']),sum(r['metrics']['active'] for r in records)/2)
        for a,b in zip(trace['segments'],trace['segments'][1:]):self.assertAlmostEqual(a['end_ns'],b['start_ns'])

    def test_free_is_disjoint_and_split_by_model_position(self):
        _,r=sample();trace=summarize_trace([r]);gaps=[s for s in trace['segments'] if not s['mask']]
        self.assertGreater(len(gaps),3)
        self.assertTrue({0,1,3,4}<={s['gap'] for s in gaps})
        self.assertTrue(all(s['parents']==['free'] for s in gaps))
        a,b=trace['envelopes']['target']
        self.assertTrue(any(s['gap']==1 and a<=s['start_ns']<s['end_ns']<=b for s in gaps))

    def test_child_overlap_does_not_double_count_parent(self):
        _,r=sample();trace=summarize_trace([r])
        children=[d for d in CHILDREN if d['parent']=='target']
        child_sum=sum(s['duration_ns'] for s in trace['segments'] for d in children if s['mask']&d['bit'])
        self.assertGreater(child_sum,trace['totals']['target'])
        self.assertTrue(any(len(s['parents'])>1 for s in trace['segments']))

    def test_missing_or_nonsequential_evidence_does_not_fabricate_positions(self):
        c,r=sample();c['free_ns']=None
        self.assertFalse(trace_record(c)['available'])
        c,r=sample();c['draft']['start_ns']=c['target']['start_ns']+2
        self.assertFalse(trace_record(c)['available'])
        unavailable=copy.deepcopy(r);unavailable['mean_trace']={'available':False,'reason':'missing'}
        result=summarize_trace([r,unavailable])
        self.assertFalse(result['available']);self.assertEqual(result['sample_count'],2);self.assertEqual(result['eligible_count'],1)

    def test_incomplete_stage_coverage_is_not_treated_as_zero(self):
        _,r=sample();r['metrics']['input']=None
        self.assertFalse(summarize_trace([r])['available'])
        self.assertFalse(summarize_trace([])['available'])

    @unittest.skipUnless(shutil.which('node'),'Node unavailable')
    def test_browser_aggregation_matches_python_for_scoped_records(self):
        records=[sample(i,i+1,str(i%2*8))[1] for i in range(4)]
        for selected in (records,records[1:3],[]):
            expected=summarize_trace(selected)
            code=MEAN_TRACE_JS+'\nconsole.log(JSON.stringify(meanTraceSummary('+json.dumps(selected)+','+json.dumps(DEFINITIONS)+')));'
            proc=subprocess.run([shutil.which('node')],input=code,text=True,encoding='utf-8',capture_output=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            actual=json.loads(proc.stdout)
            self.assertEqual(actual,expected)
