"""Independent chapter controls; subordinate views share their chapter's scope."""

CHAPTER_FILTER_JS = r'''
function overviewLocalSteps(report){
 const data=rankOverviewData(),groups=new Map(array(data.aligned_steps).map(g=>[g.step_id,g]));
 const ids=new Set(rankStepSamples(currentView('overview'),'duration_ns').map(p=>obj(groups.get(p.step.step_id)?.rank_steps)[report.rank_id]).filter(Boolean));
 return array(report.steps).filter(s=>ids.has(s.step_id));
}
function restoreChapterChoice(id,key){const e=$(id),value=params.get(key);if(e&&value!==null&&[...e.options].some(o=>o.value===value))e.value=value;}
function chapterRangeStatus(){
 const selected=rankStepSamples(currentView('overview'),'duration_ns').length;
 $('overview-filter-status').textContent='跨 Rank 汇总：'+array(rankOverviewData().rank_ids).length+' 个 Rank · '+selected+' 个共同 Step。时间线始终展示全部 Rank 的阶段均值。仅影响本节。';
 for(const [prefix,scopeId,statusId]of [['detail','detail-scope','detail-range-status'],['layer','layer-role','layer-range-status']]){
  const r=structureReport($(prefix+'-rank').value),selector=$(prefix+'-step'),scope=$(scopeId).value,count=structureSteps(r,selector.value).length;
  $(statusId).textContent='Rank '+r.rank_id+' · '+(selector.selectedOptions[0]?.textContent||'无可用 Step')+' · '+count+' 个 Step · '+({model:'全部（Target + Draft）',main:'Target',draft:'Draft'})[scope]+'。仅影响本节。';
 }
}
function renderRankReference(report,selected){
 state.traceSelection=selected.length===1?selected[0].step_id:$('detail-step').value;state.traceScope=$('detail-scope').value;state.traceStepIds=selected.map(s=>s.step_id);
 const reference=String(obj(D.rank_overview).reference_rank??meta.rank_id),available=String(report.rank_id)===reference&&meta.report_kind!=='multi_rank_timing',panel=document.querySelector('[data-report-detail="tracing"]');
 if(panel)panel.hidden=!available;$('tracing').hidden=!available;
 const note=$('rank-reference-note');note.hidden=available;note.textContent='此 Rank 的完整事件时间线未提供；上方显示所选 Step 的设备执行流。';
 if(!available)return;
 const old=state.scope;state.scope=state.traceScope;
 try{const v=currentView('tracing');tracing(v);if(v.selection==='all'){reset('observations');reset('first-summary');}else observations(v,operators(v));}finally{state.scope=old;}
}
function chooseRankStep(id){const r=structureReport($('detail-rank').value);if(id!=='overview'&&id!=='all'&&!array(r.steps).some(s=>s.step_id===id))return;$('detail-step').value=id;structureState.step=null;structureRank();persistSectionFilters();}
'''
