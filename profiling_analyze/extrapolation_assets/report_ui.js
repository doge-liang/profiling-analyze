const sheetCache=new Map();
const topicSummaries=[
 '查看归档时三种通信场景的全层周期、TPOT 和单卡吞吐。各组使用对应配置 Neff 和所选源 Rank。',
 '观察源 8 主层与 3 草稿层的完整周期与层链构成。TPOT 与吞吐按配置有效输出数换算。',
 '按主模型 HCA / CSA、草稿 SWA 分别查看层区间与算子成本，并展开逐层分布和 SWA 内部阶段。',
 '沿主模型、主→草稿、草稿→下一主的顺序查看设备跨度、任务覆盖、Host 提交与队列等待。父子阶段成本按归属查看。',
 '在相同源 Rank 和层类别上对照三种通信场景的算子增量、层链、周期及阶段明细。数值取归档配置，顶部参数用于交互外推。',
 '按 Batch 比较 EP32 / EP64 / EP128 的 send、return、total 历史通信参考。参考单位标为 unknown，估算采用比值。',
 '核对部署规模、投机配置、有效输出数、附加通信开销及外推条件。完整推导见“公式与推导条件”。',
 '查阅采样状态、Rank 选择、测量边界、版本、文件校验及原始 PMU 证据。记录卡片附有对应的 JSON 位置。'
];
const fieldNames={
 bs:'每 DP Batch Size',draft_tokens:'投机候选数 S',effective_tokens_per_round:'每轮有效新 token 数',
 base_ep:'源 EP',target_ep:'目标 EP',source_dp:'源 DP',target_dp:'目标 DP',source_devices:'源物理卡数',target_devices:'目标物理卡数',ranks_per_node:'每节点参与 Rank 数',
 source_layer_envelopes_ms:'源层区间合计 (ms)',source_internal_gap_ms:'源内部衔接合计 (ms)',residual_ms:'轮次剩余区间 (ms)',excluded_reference_layer_wall_ms:'排除参考的源层区间 (ms)',
 extra_ms_per_call:'每次 Dispatch / Combine 附加耗时 (ms)',renderer_version:'报告生成版本',profile_version:'分析版本',generated_at:'生成时间',
 main:'主模型',draft:'草稿模型',attention:'Attention 类别',rank:'Rank',warnings:'测量与估算边界',assumptions:'外推条件',
 ep32_send:'EP32 Dispatch 参考',ep32_return:'EP32 Combine 参考',ep32_total:'EP32 通信合计',
 ep64_send:'EP64 Dispatch 参考',ep64_return:'EP64 Combine 参考',ep64_total:'EP64 通信合计',
 ep128_send:'EP128 Dispatch 参考',ep128_return:'EP128 Combine 参考',ep128_total:'EP128 通信合计'
};
Object.assign(fieldNames,{role:'模型角色',name:'名称',status:'状态',reason:'原因',reasons:'原因',
 cycle_ms:'完整周期 (ms)',source_cycle_ms:'源完整周期 (ms)',duration_ms:'区间耗时 (ms)',
 wall_ms:'源层区间 (ms)',target_wall_ms:'目标层区间 (ms)',dispatch_ms:'源 Dispatch (ms)',combine_ms:'源 Combine (ms)',routed_compute_ms:'源路由 GMM (ms)',
 dispatch_target_ms:'目标 Dispatch (ms)',combine_target_ms:'目标 Combine (ms)',routed_compute_target_ms:'目标路由 GMM (ms)',
 dispatch_delta_ms:'Dispatch 增量 (ms)',combine_delta_ms:'Combine 增量 (ms)',routed_compute_delta_ms:'GMM 增量 (ms)',
 target_layers:'目标同类层数',source_layers:'源层数',reference_layers:'参考层号',samples:'参考样本数',
 source_gap_ms:'源层间衔接 (ms)',reference_gap_mean_ms:'参考层间衔接均值 (ms)',source_chain_ms:'源层链 (ms)',target_chain_ms:'目标层链 (ms)',
 source_layer_envelopes_ms:'源层区间合计 (ms)',target_layer_envelopes_ms:'目标层区间合计 (ms)',
 source_ms:'源单层 (ms)',target_ms:'目标单层 (ms)',target_total_ms:'目标同类层合计 (ms)',delta_ms:'单层增量 (ms)',cycle_share:'周期占比',
 stage_key:'阶段标识',label:'阶段 / 算子',layer:'层号',round_id:'本地 HC 周期标识',start_ns:'开始时间 (ns)',end_ns:'结束时间 (ns)',
 per_device_tokens_s:'单物理卡 token/s',global_tokens_s:'系统 token/s',tpot_ms:'TPOT (ms/token)',
 selected_rank:'所选源 Rank',source_rank:'源 Rank',extra_ms_per_call:'每次 Dispatch / Combine 附加耗时 (ms)',
 hidden_size:'隐藏维度',num_experts_per_tok:'TopK',n_routed_experts:'路由专家数',moe_intermediate_size:'MoE 中间维度',
 num_hidden_layers:'模型层数',compress_ratios:'Attention 配置序列',traffic_scope:'通信份额范围',trim_rounds:'首尾裁剪轮数',
 source_devices:'源物理卡数',target_devices:'目标物理卡数',source_chips_per_card:'源每卡参与芯片数',target_chips_per_card:'目标每卡参与芯片数'});
let reportPage=0,reportFocus=null,reportRequest=0,currentReportSelection=[];
function element(tag,text,className){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;}
async function sheetData(index){
 if(!sheetCache.has(index))sheetCache.set(index,(async()=>{
  const bytes=Uint8Array.from(atob(WORKBOOK.sheets[index].packed),c=>c.charCodeAt(0));
  const data=JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
  data.byRow=new Map(data.rows);return data;
 })());
 return sheetCache.get(index);
}
function prettyField(text){return methodDisplayText(fieldNames[text]||String(text).replaceAll('\n',' '));}
function reportChartTitle(title){return methodDisplayText(title.replace(/^源采样基线 · /,'').split(' · 目标')[0]);}
function prettyValue(cell,label=''){
 if(cell[1]===null)return '—';
 const text=String(cell[1]);
 if(cell[2]==='b')return text==='1'?'true':'false';
 if(sourceMathTex(text))return '层链与算子增量推导';
 if(/主\/草稿|模型角色/.test(label)&&text==='main')return '主模型';
 if(/主\/草稿|模型角色/.test(label)&&text==='draft')return '草稿模型';
 if(['字段','配置','项目','配置/核心字段','来源','通信参数','本次条件/限制','本次原因/限制'].includes(label)&&fieldNames[text])return fieldNames[text];
 if(/ID|标识|SHA|signature/i.test(label))return text;
 if(!/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(text))return methodDisplayText(text);
 const value=Number(text);
 if(!Number.isFinite(value))return text;
 if(Number.isInteger(value)&&!Number.isSafeInteger(value))return text;
 const format=WORKBOOK.styles[cell[3]]?.format||'';
 if(format.includes('%'))return (value*100).toFixed(1)+'%';
 if(Number.isInteger(value)&&(/数|轮次|序号|Batch|^BS|^S$|EP|DP|层号/.test(label)||Math.abs(value)>=1000))return value.toLocaleString('zh-CN');
 if(value!==0&&Math.abs(value)<.000001)return value.toExponential(3);
 return value.toLocaleString('zh-CN',{minimumFractionDigits:0,maximumFractionDigits:Math.abs(value)<.001?6:3});
}
function showReportValue(block,label,cell){
 $('valueTitle').textContent=prettyField(label);
 $('valueContent').replaceChildren();
 const formula=sourceMathTex(cell[1]);
 if(formula){const details=element('details');details.append(element('summary','来源表达式'),element('pre',String(cell[1])));$('valueContent').append(equationNode(formula),details);}
 else $('valueContent').append(element('pre',cell[1]===null?'未记录':String(cell[1])));
 $('valueContext').textContent=[block.title,block.case,block.rank,dcNames[block.method]].filter(Boolean).join(' · ');
 $('valueDialog').showModal();
}
function rowValues(data,row){return (data.byRow.get(row)||[]).filter(c=>c[1]!==null&&c[1]!=='');}
function recordMatches(block,cells){
 const selectedCase=$('reportCase').value,selectedRank=$('reportRank').value,selectedMethod=$('reportMethod').value;
 const values=cells.map(c=>String(c[1]??''));
 const caseColumns=block.headers.filter(([,label])=>/^case$|采样组合/i.test(label)).map(([column])=>column);
 const cases=caseColumns.length?cells.filter(c=>caseColumns.includes(c[0])).map(c=>String(c[1])):values.filter(v=>/^bs\d+-s\d+$/.test(v));
 const rankColumns=block.headers.filter(([,label])=>/^rank$|采样rank|所选rank/i.test(label)).map(([column])=>column);
 const ranks=cells.filter(c=>rankColumns.includes(c[0])).map(c=>String(c[1]));
 const methodValues=values.filter(v=>/^方法[一二]（/.test(v)||/^method[123]$/.test(v));
 if(selectedCase!=='all'&&cases.length&& !cases.includes(selectedCase))return false;
 if(selectedRank!=='all'&&ranks.length&& !ranks.includes(selectedRank))return false;
 if(selectedMethod!=='all'&&methodValues.length&&!methodValues.some(v=>v===selectedMethod||v.startsWith(selectedMethod==='method1'?'方法一':selectedMethod==='method2'?'方法二':'方法三')))return false;
 return true;
}
async function selectedReportBlocks(){
 const topic=Number($('reportTopic').value),selectedCase=$('reportCase').value,rank=$('reportRank').value,method=$('reportMethod').value;
 const search=$('reportSearch').value.trim().toLowerCase();
 const candidates=REPORT.blocks.filter(b=>b.topic===topic&&(!reportFocus||b.id===reportFocus)&&(selectedCase==='all'||!b.case||b.case===selectedCase)&&(rank==='all'||!b.rank||b.rank===rank)&&(method==='all'||!b.method||b.method===method));
 const selected=[];
 for(const block of candidates){
  const data=await sheetData(block.sheet);
  const headingMatch=(block.title+' '+Object.values(block.context||{}).join(' ')+' '+(block.source_path||'')+' '+block.headers.map(h=>h[1]).join(' ')).toLowerCase().includes(search);
  const rows=block.rows.filter(row=>{const cells=rowValues(data,row);return recordMatches(block,cells)&&(!search||headingMatch||cells.some(c=>String(c[1]).toLowerCase().includes(search)));});
  if(rows.length)selected.push({block,data,rows});
 }
 return selected.sort((a,b)=>(a.block.priority??5)-(b.block.priority??5)||(a.block.kind==='prose')-(b.block.kind==='prose'));
}
function reportCell(block,cell,label,compact=false){
 const td=element('td');
 if(!cell){td.textContent='—';return td;}
 const formula=sourceMathTex(cell[1]);
 if(formula)td.append(equationNode(formula));
 else if(compact&&cell[2]!=='n')td.append(element('span',prettyValue(cell,label),'rank-cell-preview'));
 else td.textContent=prettyValue(cell,label);
 if(cell[2]==='n')td.className='report-number';
 td.tabIndex=0;td.title='查看完整值';
 td.onclick=()=>showReportValue(block,label,cell);
 td.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();showReportValue(block,label,cell);}};
 return td;
}
function labelledTable(block,data,rows){
 const columns=new Map(block.headers.map(([index,label])=>[index,prettyField(label)]));
 for(const row of rows)for(const cell of rowValues(data,row))if(!columns.has(cell[0]))columns.set(cell[0],'补充说明 '+(columns.size+1));
 const fields=[...columns].sort((a,b)=>a[0]-b[0]);
 const wrapper=element('div',undefined,'report-table-wrap'),table=element('table',undefined,'report-table');
 const compact=/\/source\/per_rank$/.test(block.source_path||'')||block.title==='源实测基线 · 逐 Rank 统计';
 if(compact)table.classList.add('rank-summary-table');
 const head=element('thead'),headRow=element('tr');fields.forEach(([,label])=>headRow.append(element('th',label)));head.append(headRow);table.append(head);
 const body=element('tbody');let page=0;const size=16;
 const previous=element('button','前一组记录'),next=element('button','后一组记录'),status=element('span',undefined,'pager');
 const draw=()=>{
  body.replaceChildren();
  for(const row of rows.slice(page*size,(page+1)*size)){
   const cells=new Map(rowValues(data,row).map(c=>[c[0],c]));const tr=element('tr');
   for(const [index,label]of fields)tr.append(reportCell(block,cells.get(index),label,compact));body.append(tr);
  }
  previous.disabled=page===0;next.disabled=(page+1)*size>=rows.length;
  status.textContent=`记录 ${page*size+1}–${Math.min(rows.length,(page+1)*size)} / ${rows.length}`;
 };
 previous.onclick=()=>{page--;draw();};next.onclick=()=>{page++;draw();};
 table.append(body);wrapper.append(table);draw();
 const outer=element('div');
 if(compact)outer.append(element('p','长文本单行显示，点击单元格或按 Enter 查看完整内容。','sub'));
 outer.append(wrapper);
 if(rows.length>size){const pager=element('div',undefined,'record-pagination');pager.append(previous,status,next);outer.append(pager);}
 return outer;
}
function narrativeContent(block,data,rows){
 const container=element('div',undefined,'report-prose');
 for(let rowIndex=0;rowIndex<rows.length;rowIndex++){
  const row=rows[rowIndex];
  const cells=rowValues(data,row);
  const next=rowIndex+1<rows.length?rowValues(data,rows[rowIndex+1]):[];
  if(cells.length>1&&cells.length===next.length&&cells.every((c,i)=>c[0]===next[i][0]&&!Number.isFinite(Number(c[1])))&&next.every(c=>Number.isFinite(Number(c[1])))){
   const list=element('dl',undefined,'report-facts');
   cells.forEach((cell,index)=>{const label=prettyField(String(cell[1])),dd=element('dd',prettyValue(next[index],label));dd.onclick=()=>showReportValue(block,label,next[index]);list.append(element('dt',label),dd);});container.append(list);rowIndex++;continue;
  }
  if(cells.length===1){const value=cells[0][1];const tex=sourceMathTex(value);container.append(tex?equationNode(tex):element('p',methodDisplayText(value)));}
  else{
   const list=element('dl',undefined,'report-facts');
   for(let i=0;i<cells.length;i+=2){
    const label=prettyField(String(cells[i][1])),dt=element('dt',label),dd=element('dd');
    const value=cells[i+1];if(value){const tex=sourceMathTex(value[1]);dd.append(tex?equationNode(tex):element('span',prettyValue(value,label)));dd.tabIndex=0;dd.onclick=()=>showReportValue(block,label,value);}else dd.textContent='';list.append(dt,dd);
   }
   container.append(list);
  }
 }
 return container;
}
function reportCard(selection){
 const {block,data,rows}=selection;
 const card=element('article',undefined,'analysis-card');card.id=block.id;
 const heading=element('div',undefined,'heading');heading.append(element('h3',methodDisplayText(block.title)));
 const context=[block.case,block.rank,block.method?dcNames[block.method]:null].filter(Boolean).join(' · ');
 if(context)heading.append(element('span',context,'report-context'));card.append(heading);
 const owner=block.context||{},ownership=[owner.role?prettyValue([0,owner.role], '模型角色'):null,owner.attention,
  owner.layer!==undefined?'层 '+owner.layer:null,owner.round_id!==undefined?'周期 '+owner.round_id:null,owner.operator].filter(value=>value!==null&&value!==undefined);
 if(ownership.length)card.append(element('p',ownership.join(' · '),'sub'));
 if(block.source_path!==undefined){const location=element('details',undefined,'report-source-location');location.append(element('summary',block.source_path.startsWith('/evidence_tables/')?'声明 CSV 的报告记录位置':'原生 JSON 位置'),element('code',block.source_path||'/（根对象）'));card.append(location);}
 if(block.kind==='table'&&block.headers.some(([,label])=>label.includes('公式'))){
  for(const row of rows){const cells=rowValues(data,row),formula=cells.find(c=>sourceMathTex(c[1]));
   if(!formula){card.append(labelledTable(block,data,[row]));continue;}
   card.append(element('h4',methodDisplayText(cells[0][1])));
   card.append(element('p',cells.slice(1).filter(c=>c!==formula).map(c=>prettyValue(c)).join(' · '),'sub'));
   card.append(equationNode(sourceMathTex(formula[1])));
  }
 }
 else if(block.kind==='table')card.append(labelledTable(block,data,rows));
 else if(block.kind==='prose'){
  const detail=element('details');detail.append(element('summary','阅读统计口径与条件'),narrativeContent(block,data,rows));card.append(detail);
 }else card.append(narrativeContent(block,data,rows));
 if(block.notes?.length){const notes=element('details',undefined,'report-notes');notes.append(element('summary','统计口径与条件'));notes.addEventListener('toggle',()=>{if(notes.open&&notes.children.length===1)notes.append(narrativeContent(block,data,block.notes));});card.append(notes);}
 return card;
}
async function renderAnalysisReport(){
 const request=++reportRequest;
 $('reportScope').textContent='正在载入当前分析主题…';$('exportReport').disabled=true;
 const selected=await selectedReportBlocks();if(request!==reportRequest)return;
 currentReportSelection=selected;
 const pages=Math.max(1,Math.ceil(selected.length/5));reportPage=Math.max(0,Math.min(reportPage,pages-1));
 $('reportBlocks').replaceChildren();
 for(const selection of selected.slice(reportPage*5,(reportPage+1)*5))$('reportBlocks').append(reportCard(selection));
 if(!selected.length)$('reportBlocks').append(element('p','当前筛选没有匹配的分析记录。可调整采样组合、Rank 或关键词。','chart-empty'));
 $('reportPageStatus').textContent=`${reportPage+1} / ${pages} 组 · ${selected.length} 项分析`;
 $('reportPrevious').disabled=reportPage===0;$('reportNext').disabled=reportPage>=pages-1;
 $('clearReportFocus').hidden=!reportFocus;
 const topic=Number($('reportTopic').value),chosen=DATA.cases.find(c=>c.id===$('reportCase').value);
 let summary=topicSummaries[topic];
 if(chosen&&[1,3].includes(topic)&&($('reportRank').value==='all'||$('reportRank').value===chosen.rank)){
  const measured=chosen.methods[0];
  summary+=` ${chosen.id} 的所选源 Rank 为 ${chosen.rank}，完整周期 ${n(measured.source_cycle)} ms，主模型层链 ${n(measured.source_main_wall+measured.main_gap)} ms，草稿层链 ${n(measured.source_draft_wall+measured.draft_gap)} ms，剩余区间 U ${n(measured.residual)} ms，占周期 ${(measured.residual/measured.source_cycle*100).toFixed(1)}%。`;
 }
 $('reportTopicSummary').textContent=summary;
 const search=$('reportSearch').value.trim();
 $('reportScope').textContent=[REPORT.topics[Number($('reportTopic').value)],$('reportCase').selectedOptions[0].text,$('reportRank').selectedOptions[0].text,$('reportMethod').selectedOptions[0].text,search?'查找 '+search:null].filter(Boolean).join(' · ');
 $('exportReport').disabled=false;
}
async function followWorkbookLink(link){
 const match=link.replace(/^#/,'').match(/^'?(.+?)'?!\$?[A-Z]+\$?(\d+)/);
 if(!match)return;
 const index=WORKBOOK.sheets.findIndex(s=>s.name===match[1].replaceAll("''","'")),row=Number(match[2]);
 const block=REPORT.blocks.find(b=>b.sheet===index&&(b.rows.includes(row)||b.header_row===row));
 if(!block)return;
 $('reportTopic').value=block.topic;$('reportCase').value=block.case||'all';$('reportRank').value=block.rank||'all';$('reportMethod').value=block.method||'all';$('reportSearch').value='';
 reportFocus=block.id;reportPage=0;await renderAnalysisReport();$('analysisReport').scrollIntoView({block:'start'});
}
function initializeReport(){
 REPORT.topics.forEach((topic,index)=>{const option=element('option',topic);option.value=index;$('reportTopic').append(option);});$('reportTopic').value='1';
 const allCases=element('option','全部采样组合');allCases.value='all';$('reportCase').append(allCases);
 for(const id of DATA.case_names){const option=element('option',id);option.value=id;$('reportCase').append(option);}$('reportCase').value=DATA.cases[0]?.id||'all';
 for(const rank of DATA.ranks){const option=element('option',rank);option.value=rank;$('reportRank').append(option);}
 for(const id of ['reportTopic','reportCase','reportRank','reportMethod'])$(id).onchange=()=>{reportFocus=null;reportPage=0;renderAnalysisReport();};
 let timer;$('reportSearch').oninput=()=>{clearTimeout(timer);$('exportReport').disabled=true;timer=setTimeout(()=>{reportFocus=null;reportPage=0;renderAnalysisReport();},180);};
 $('reportPrevious').onclick=()=>{reportPage--;renderAnalysisReport();};$('reportNext').onclick=()=>{reportPage++;renderAnalysisReport();};
 $('clearReportFocus').onclick=()=>{reportFocus=null;reportPage=0;renderAnalysisReport();};$('closeValue').onclick=()=>$('valueDialog').close();
 $('exportReport').onclick=()=>{
  const rows=[['分析主题','采样组合','Rank','方法','分析项','数据记录位置','字段','原始值']];
  for(const {block,data,rows:recordRows}of currentReportSelection)for(const number of recordRows)for(const cell of rowValues(data,number)){
   const label=block.headers.find(([column])=>column===cell[0])?.[1]||'说明';rows.push([REPORT.topics[block.topic],block.case,block.rank,block.method?dcNames[block.method]:'',methodDisplayText(block.title),block.source_path,prettyField(label),cell[1]]);
  }
  csv('10T_当前主题分析.csv',rows);
 };
 $('coverageInfo').textContent=`来源覆盖原生解析 JSON 的完整层、阶段、周期、算子、配置与复核记录。当前报告包含 ${REPORT.coverage.record_cells.toLocaleString()} 个数据字段，原始精度可在记录详情中查看。`;
 renderReportEquations();renderAnalysisReport();
}
