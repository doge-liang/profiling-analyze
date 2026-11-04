import re
import shutil
import subprocess
import unittest

from profiling_analyze.workload_html import _JS, _HTML


@unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
class SectionFilterTests(unittest.TestCase):
    def test_chapters_are_independent_and_details_share_their_chapter(self):
        functions = _JS[_JS.index('const sectionIds='): _JS.index('function selectedSteps(')]
        functions += '\n' + re.search(r'^function chooseStep\(.*$', _JS, re.M)[0]
        code = functions + r'''
const assert=require('node:assert/strict');
const steps=[{step_id:'first'},{step_id:'second'}];
const array=x=>Array.isArray(x)?x:[];
const meta={overview_step_ids:['second']};
const state={scope:'model',sectionSteps:Object.fromEntries(sectionIds.map(s=>[s,'overview']))};
const views=['overview','first','second'].flatMap(selection=>['model','main','draft'].map(scope=>({selection,scope,step_ids:selection==='overview'?['second']:[selection],metrics:{value:selection}})));
const before=JSON.stringify(views);let rendered=0,location=null;
const render=()=>rendered++;
const chooseRankStep=id=>{state.traceSelection=id;render();};
const controls={'pipeline-rank':'0','detail-rank':'1','detail-step':'first','detail-scope':'draft','layer-rank':'0','layer-step':'overview','layer-role':'main','layer-id':'main:0','layer-resource':'cube'};
const $=id=>({value:controls[id]});
const window={location:{search:'?step=first&unrelated=kept',hash:'#resources'},history:{replaceState:(_,__,url)=>location=url}};
chooseStep('first','resources');
assert.equal(currentView('resources').selection,'first');
for(const section of ['overview','pareto','heatmap','contributions','signatures','validation'])assert.equal(currentView(section).selection,'first');
assert.equal(currentView('specifications').selection,'overview');
assert.equal(currentView('tracing').selection,'overview');
assert.equal(currentView().selection,'overview','Report header must use the full overview');
chooseStep('second','pareto');chooseStep('first','tracing');
assert.equal(currentView('resources').selection,'second');assert.equal(currentView('pareto').selection,'second');
state.scope='draft';
state.traceScope='main';
assert.equal(currentView('resources').scope,'model');assert.equal(currentView('pareto').scope,'model');assert.equal(currentView('tracing').scope,'main');
chooseStep('missing','resources');chooseStep('first','invalid-section');
assert.equal(rendered,3,'Invalid selections must not change any section');
persistSectionFilters();
let url=new URL(location,'https://example.invalid/');
assert.equal(url.searchParams.get('step'),null);
assert.equal(url.searchParams.get('resourcesStep'),null);
assert.equal(url.searchParams.get('paretoStep'),null);
assert.equal(url.searchParams.get('tracingStep'),null);
assert.equal(url.searchParams.get('overviewStep'),'second');
assert.equal(url.searchParams.get('detailRank'),'1');assert.equal(url.searchParams.get('detailScope'),'draft');
assert.equal(url.searchParams.get('layerRank'),'0');assert.equal(url.searchParams.get('layerRole'),'main');
assert.equal(url.searchParams.get('scope'),null);
assert.equal(url.searchParams.get('unrelated'),'kept');assert.equal(url.hash,'#resources');
chooseStep('overview','resources');persistSectionFilters();
url=new URL(location,'https://example.invalid/');assert.equal(url.searchParams.get('resourcesStep'),null);
assert.equal(url.searchParams.get('overviewStep'),null);assert.equal(url.searchParams.get('detailStep'),'first');
assert.equal(JSON.stringify(views),before,'Filtering must not change aggregate data');
'''
        result = subprocess.run([shutil.which('node'), '-e', code],
                                capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        toolbar = re.search(r'<div id="chapter-toolbar".*?</div>', _HTML, re.S)[0]
        self.assertNotIn('统计轮次', toolbar)
        self.assertNotIn('step-select', toolbar)
        self.assertNotIn('<select', toolbar)
        self.assertNotIn('scope-select', _HTML)


if __name__ == '__main__':
    unittest.main()
