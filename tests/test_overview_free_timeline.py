import shutil
import subprocess
import unittest

from profiling_analyze.overview_free_timeline import FREE_TIMELINE_JS
from profiling_analyze.overview_trace_html import OVERVIEW_TRACE_JS


@unittest.skipUnless(shutil.which('node'), 'Node unavailable')
class OverviewFreeTimelineTests(unittest.TestCase):
    def test_partition_conservation_clocks_overlap_and_complete_rank_cohort(self):
        code = OVERVIEW_TRACE_JS + FREE_TIMELINE_JS + r'''
const assert=require('node:assert/strict'),array=x=>Array.isArray(x)?x:[],obj=x=>x&&typeof x==='object'?x:{};
const origin=1789006542000000000n,stamp=n=>String(origin+BigInt(n));
function sample(stage,ints){return {side:'npu',stage,step_id:'s0',status:stage==='free'?'available':'partial',clock_id:'clock0',duration_ns:ints.reduce((n,[a,b])=>n+b-a,0),intervals:ints.map(([a,b])=>({start_ns:stamp(a),end_ns:stamp(b)}))};}
const samples=[sample('input_prepare',[[0,5],[25,30]]),sample('target',[[20,40]]),sample('sampling_verify',[[45,50]]),sample('draft',[[70,90]]),{...sample('free',[[5,20],[40,45],[50,65],[90,100]]),window_start_ns:stamp(0),window_end_ns:stamp(100)}];
const original=JSON.stringify(samples),result=overviewSplitNpuSample(samples);
assert.equal(result.window_ns,100);assert.equal(result.free_ns,45);
assert.deepEqual(result.rows.map(r=>r.parts.free),[15,0,5,0,15,0,10]);
assert.equal(result.rows[1].parts.target,15);assert.equal(result.rows[1].parts.overlap,5);
assert.equal(result.rows[4].parts.unclassified,5);
assert.equal(result.rows.reduce((n,r)=>n+Object.values(r.parts).reduce((a,b)=>a+b,0),0),100);
const tracing=overviewNpuTracingRows(result);
assert.equal(tracing[0].start,0);assert.equal(tracing.at(-1).end,100);
assert(tracing.every((r,i)=>r.end-r.start===r.duration&&(!i||r.start===tracing[i-1].end)));
assert.equal(tracing.filter(r=>r.kind==='free').reduce((n,r)=>n+r.duration,0),45);
assert.deepEqual(tracing.filter(r=>r.position==='inside_target').map(r=>r.kind),['target','overlap']);
assert(tracing.find(r=>r.position==='sampling_to_draft'&&r.kind==='free').label.includes('Draft 前'));
const lanes=overviewNpuTracingLanes(result),freeLane=lanes.filter(l=>l.kind==='free');
assert.equal(freeLane.length,1);assert.equal(freeLane[0].duration,45);
assert.deepEqual(freeLane[0].segments.map(s=>[s.start,s.end]),[[5,20],[40,45],[55,70],[90,100]]); // Mean decomposition, not original event positions.
assert.equal(lanes.reduce((n,l)=>n+l.duration,0),100);
assert.equal(new Set(lanes.map(l=>l.kind)).size,lanes.length);
// Draft sampling may recur after the Draft model; it must not stretch the
// Target sampler envelope across Draft or force the whole chart to fallback.
const repeated=JSON.parse(original);repeated.at(-1).intervals[3].start_ns=stamp(95);repeated.at(-1).duration_ns=40;
const later=sample('sampling_verify',[[90,95]]);later.intervals[0].model_role='draft';repeated.push(later);
const repeatedResult=overviewSplitNpuSample(repeated);assert.equal(repeatedResult.window_ns,100);
assert.equal(repeatedResult.rows[6].parts.sampling_verify,5);assert.equal(repeatedResult.rows[3].span_ns,5);
assert.equal(JSON.stringify(samples),original);
const broken=JSON.parse(original);broken[1].clock_id='different';assert(!overviewSplitNpuSample(broken).rows);
assert(!overviewSplitNpuSample(samples.filter(s=>s.stage!=='draft')).rows);
const invalid=JSON.parse(original);invalid.at(-1).duration_ns++;assert(!overviewSplitNpuSample(invalid).rows);
assert(!overviewSplitNpuSample([...samples,sample('input_prepare',[[60,62]])]).rows);
const reversed=JSON.parse(original);reversed[3]=sample('draft',[[40,90]]);assert(!overviewSplitNpuSample(reversed).rows);
const empty=JSON.parse(original);empty.at(-1).status='unavailable';assert(!overviewSplitNpuSample(empty).rows);
const data={rank_ids:['a','b'],aligned_steps:[{step_id:'common0',rank_steps:{a:'s0',b:'s0'}},{step_id:'common1',rank_steps:{a:'s1',b:'s1'}}]};
const all=[...samples,...samples.map(s=>({...s,step_id:'s1'}))],bundles={a:{phase_samples:all},b:{phase_samples:samples}};
const rankOverviewData=()=>data,stageRankReport=()=>({}),supplementaryFor=r=>bundles[r];
const aggregate=overviewMeanNpuSplit([{step_id:'common0'},{step_id:'common1'}]);
assert.deepEqual(aggregate.rank_ids,['a']);assert.equal(aggregate.sample_count,2);assert.equal(aggregate.excluded.length,1);
assert.equal(aggregate.rows.reduce((n,r)=>n+r.parts.free,0),45);
const single=overviewMeanNpuSplit([{step_id:'common0'}]);assert.deepEqual(single.rank_ids,['a','b']);assert.equal(single.sample_count,2);
'''
        result = subprocess.run([shutil.which('node')], input=code, text=True, encoding='utf-8', capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
