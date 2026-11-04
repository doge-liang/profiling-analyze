"""Scoped sticky filter bars; retain the original controls and event handlers."""

STICKY_CSS = r'''
/* BEGIN_REPORT_STICKY_CONTROLS */
:root{--report-nav-height:66px}
#chapter-toolbar{position:sticky;top:0;z-index:100;background:#fff}
main>section{--report-filter-height:0px;--report-local-height:0px;scroll-margin-top:calc(var(--report-nav-height) + 12px)}
main>section [id]{scroll-margin-top:calc(var(--report-nav-height) + var(--report-filter-height) + var(--report-local-height) + 24px)}
/* Focused sticky controls are already visible. Anchor clearance here makes
   native selects scroll the document on focus, even though the bar stays put. */
.report-sticky-control[id],.report-sticky-control [id]{scroll-margin:0}
.report-sticky-scope{display:flow-root;min-width:0}
.report-sticky-control{position:sticky!important;top:calc(var(--report-nav-height) + var(--report-filter-height) + 8px);z-index:30;display:flex;align-items:center;flex-wrap:wrap;gap:10px 16px;max-width:100%;padding:10px 12px;background:#f5f8fc;border:1px solid #dbe4ef;border-radius:7px;box-shadow:0 -8px 0 #fff,0 3px 7px #192c4510}
.report-sticky-control.chapter-controls{top:var(--report-nav-height);z-index:40}
.report-sticky-control label{display:flex;align-items:center;gap:7px;max-width:100%;min-width:0}
.report-sticky-control select{min-width:0;max-width:100%}
.report-sticky-control input[type=range]{max-width:100%}
@media print{#chapter-toolbar,.report-sticky-control{position:static!important;box-shadow:none}}
/* END_REPORT_STICKY_CONTROLS */
'''

STICKY_JS = r'''
// BEGIN_REPORT_STICKY_CONTROLS
function initializeStickyControls(){
 const nav=$('chapter-toolbar');if(!nav||nav.dataset.stickyControlsReady)return;nav.dataset.stickyControlsReady='1';
 const controls=new Set(document.querySelectorAll('.chapter-controls'));
 function localControl(id,endId,endDetails=false){
  const element=$(id),last=$(endId);if(!element||!last)return;
  let bar=element.closest('.phase-trace-controls,.overview-trend-controls,.tabs');
  if(!bar){const label=element.closest('label')||element;bar=create('div');label.before(bar);bar.append(label);}
  const end=endDetails?last.closest('details'):last;
  if(!end||bar.parentElement!==end.parentElement)return;
  const scope=create('div',undefined,'report-sticky-scope');scope.dataset.controlScope=id;bar.before(scope);
  let current=bar;while(current){const next=current.nextSibling;scope.append(current);if(current===end)break;current=next;}
  bar.dataset.stickyFor=id;controls.add(bar);
 }
 for(const [id,end,details]of [
  ['mtp-acceptance-assumption','mtp-throughput-table'],
  ['phase-trace-start','overview-phase-trace-selection'],['dp-sync-step','dp-sync-evidence'],
  ['layer-call','layer-flow'],['layer-resource','layer-contribution-signature'],
  ['supplementary-rank','supplementary-downloads'],['overview-trend-metric','overview-trend-chart'],
  ['resource-trend-metric','resource-trend-chart'],['pareto-mode','pareto-table',true],
  ['metric-tabs','auxiliary-table',true]
 ])localControl(id,end,details);
 for(const bar of controls)bar.classList.add('report-sticky-control');
 let scheduled=false;
 const assign=(element,key,value)=>{if(element.style.getPropertyValue(key)!==value)element.style.setProperty(key,value);};
 function measure(){
  scheduled=false;
  const navHeight=Math.ceil(nav.getBoundingClientRect().height),sections=[...document.querySelectorAll('main>section')];
  const sizes=sections.map(section=>{const bars=[...controls].filter(bar=>bar.closest('section')===section&&bar.getClientRects().length),primary=bars.find(bar=>bar.classList.contains('chapter-controls'));
   return {section,primary:primary?Math.ceil(primary.getBoundingClientRect().height):0,local:Math.max(0,...bars.filter(bar=>bar!==primary).map(bar=>Math.ceil(bar.getBoundingClientRect().height)))};
  });
  assign(document.documentElement,'--report-nav-height',navHeight+'px');
  for(const item of sizes){assign(item.section,'--report-filter-height',item.primary+'px');assign(item.section,'--report-local-height',item.local+'px');}
 }
 const schedule=()=>{if(!scheduled){scheduled=true;requestAnimationFrame(measure);}};
 if(typeof ResizeObserver==='function'){const observer=new ResizeObserver(schedule);observer.observe(nav);for(const bar of controls)observer.observe(bar);}
 window.addEventListener('resize',schedule);document.addEventListener('toggle',schedule,true);measure();
}
// END_REPORT_STICKY_CONTROLS
'''
