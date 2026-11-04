"""Shared rank-local operator scope, resource view and evidence details."""

OPERATOR_DETAIL_JS = r'''
function structureOperatorCalls(r,ids,role,partition,calls){
 if(partition!=='all')return calls.filter(c=>c.partition===partition);
 const reference=String(obj(D.rank_overview).reference_rank??meta.rank_id),source=String(r.rank_id)===reference?D:r;
 const local=array(source.views).filter(v=>ids.has(v.selection)&&v.scope===role);
 if(local.length===ids.size&&local.some(v=>array(v.operators).length))return local;
 // Timing reports may only carry variant durations. Never borrow another Rank's ratios.
 const samples=array(D.rank_operators?.samples).filter(s=>String(s.rank_id)===String(r.rank_id)&&ids.has(s.step_id)&&s.scope===role);
 return samples;
}
function structureResourceView(){
 const bars=$('layer-resource-view').value==='bars';
 $('layer-operator-heatmap').hidden=bars;$('layer-operator-contribution').hidden=!bars;$('layer-resource-metric').hidden=!bars;
 persistSectionFilters();
}
function structureEvidenceLinks(r){
 const parent=reset('operator-evidence-links'),reference=String(obj(D.rank_overview).reference_rank??meta.rank_id);
 const source=String(r.rank_id)===reference?assets:obj(r.assets);
 for(const [key,path]of Object.entries(source))if(/csv|kernel|signature|evidence|audit/i.test(key)&&!/^timeline_/.test(key))link(parent,key,path);
 if(D.assets?.operator_statistics_csv&&String(r.rank_id)!==reference)link(parent,'跨 Rank 算子统计 CSV',D.assets.operator_statistics_csv);
}
function structureSignatureSelection(ops){
 const selected=ops.find(op=>op.key===structureState.operator);if(!selected)structureState.operator=null;
 for(const button of $('layer-analysis').querySelectorAll('[data-layer-operator]'))button.setAttribute('aria-pressed',String(button.dataset.layerOperator===structureState.operator));
 for(const row of $('layer-analysis').querySelectorAll('[data-operator-row]'))row.dataset.selected=String(row.dataset.operatorRow===structureState.operator);
 const panel=reset('operator-detail');panel.hidden=!selected;if(!selected)return;
 panel.setAttribute('role','region');panel.setAttribute('aria-label','算子完整签名');panel.dataset.selectedOperator=selected.key;
 panel.append(create('h4',selected.name+' · 完整签名'));
 const fields=['输入 Shape','输入 Dtype','输入 Format','输出 Shape','输出 Dtype','输出 Format'],shown=x=>x===null||x===undefined||x===''?'未采集':text(x);
 table(panel,['字段','值'],[['算子名',selected.name],...fields.map((label,i)=>[label,shown(selected.signature[i])]),['Stream ID',selected.streams.length?selected.streams.join('\n'):'未采集'],['签名 ID',selected.signatureIds.length?selected.signatureIds.join('\n'):'未采集'],['调用次数',selected.count],['累计耗时',ms(selected.duration_ns)]]);
 details(panel,'源事件、资源计数器与估算（按来源范围列出）',selected.evidence);
 note(panel,'源事件 ID 为内嵌证据样例；完整记录见下方 CSV。不同 Step / 调用的计数器与估算分别保留。');
}
function selectOperator(name,selection){
 const reference=String(obj(D.rank_overview).reference_rank??meta.rank_id);
 $('layer-rank').value=reference;structureStepOptions('layer');$('layer-step').value=selection||'overview';$('layer-role').value='model';
 structureState.layerRestored=true;structureLayer();$('layer-id').value='all';structureLayer();
 const button=[...$('layer-operator-duration').querySelectorAll('[data-layer-operator]')].find(b=>b.textContent===name);
 if(button)button.click();$('layer-analysis').scrollIntoView({behavior:'smooth',block:'start'});
}
function crossOperatorView(){
 const selection=$('operator-step').value||'overview',groups=array(rankOverviewData().aligned_steps);
 return {selection,step_ids:groups.filter(g=>selection==='overview'?!g.excluded_from_overview:g.step_id===selection).map(g=>g.step_id)};
}
function renderCrossOperators(){
 const old=state.scope;state.scope=$('operator-scope').value;
 try{pareto(crossOperatorView(),[]);}finally{state.scope=old;}
 persistSectionFilters();
}
function initializeCrossOperators(){
 const controls=create('div',undefined,'structure-controls');
 $('pareto-context').before(controls);
 for(const [id,label,choices]of [['operator-step','共同 Step 范围',[['overview','共同有效 Step'],...array(rankOverviewData().aligned_steps).map(g=>[g.step_id,g.step_id])]],['operator-scope','模型范围',[['model','全部（Target + Draft）'],['main','Target'],['draft','Draft']]]]){
  const wrapper=create('label',label+' '),select=create('select');select.id=id;wrapper.append(select);controls.append(wrapper);
  for(const [value,label]of choices){const option=create('option',label);option.value=value;select.append(option);}restoreChapterChoice(id,id==='operator-step'?'operatorStep':'operatorScope');select.addEventListener('change',renderCrossOperators);
 }
}
'''
