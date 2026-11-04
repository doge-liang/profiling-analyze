"""Capture-source presentation shared by the report and standalone source audit."""
import html
from pathlib import Path

CAPTURE_HTML = r'''<h3>前端 Trace 与原始数据库证据</h3><div id="capture-source-evidence"></div>'''

CAPTURE_JS = r'''
function renderCaptureSources(bundle){
 const root=reset('capture-source-evidence'),data=obj(bundle.capture_sources);
 if(!Object.keys(data).length){empty(root,'此报告尚未接入前端 Trace / 数据库证据，可用 sources 命令检查原始采集目录。');return;}
 note(root,data.policy);
 for(const f of array(data.frontend)){
  root.append(create('h4','前端进程命名调用 · '+f.status));
  note(root,'来源：'+obj(f.source).path+'；已扫描 '+f.event_count+' 个事件。未建立请求或 Rank / Step 关联；共享文件不能按 Rank 累加。');
  table(root,['模块 / 函数','PID / TID','调用次数','含子调用累计','线程内区间并集','单次平均','单次最大'],array(f.rows).map(r=>[r.module+'.'+r.function,r.pid+' / '+r.tid,r.count,ms(r.inclusive_sum_ns),ms(r.thread_union_ns),ms(r.mean_ns),ms(r.max_ns)]));
  note(root,'同一函数内去除重叠；不同函数可嵌套，不相加为端到端时延。generate 调用可能包含协程恢复，不等于请求数。');
  details(root,'前端时间基准与 Trace 元数据',{metadata:f.trace_metadata,timestamp_basis:f.timestamp_basis,association:f.association});
 }
 for(const d of array(data.databases)){
  root.append(create('h4','数据库 · '+d.kind+' · '+d.status));note(root,obj(d.source).path);
  table(root,['数据表','原始行数','状态'],array(d.tables).map(t=>[t.name,t.row_count,t.status==='empty'?'空表':'有记录']));
  if(array(d.pmu).length){table(root,['PMU 字段','记录数 / 数值有效数','原值合计','原值最小','原值最大'],array(d.pmu).map(r=>[r.field??'名称缺失',r.record_count+' / '+r.numeric_count,r.raw_sum??'未提供',r.raw_min??'未提供',r.raw_max??'未提供']));note(root,'保留数据库原单位。ratio 的合计没有利用率含义；不与 kernel CSV 重复相加。');}
  if(array(d.task_wait).length){table(root,['算子','任务数 / waitNs 有效数','waitNs 原值累计（ms）','waitNs 原值最大（ms）'],array(d.task_wait).map(r=>[r.name,r.task_count+' / '+r.valid_count,r.wait_ns_sum==null?'未提供':ms(r.wait_ns_sum),r.wait_ns_max==null?'未提供':ms(r.wait_ns_max)]));note(root,'waitNs 是导出字段，不自动等于 Host 等待、通信阻塞或优化可消除时间。');}
  details(root,'数据库身份、任务范围、专家表与检查结果',{metadata:d.metadata,rank_map:d.rank_map,identity_status:d.identity_status,task_groups:d.task_groups,expert_rows:d.expert_rows,issues:d.issues});
 }
 table(root,['原始记录','状态','解释'],array(data.raw_records).map(r=>[obj(r.source).path,r.status,r.reason]));
 for(const d of array(data.diagnostics))details(root,'解析日志告警',{source:d.source,rows:d.rows});
 const prefix=array(D.supplementary_reports).length?'ranks/'+bundle.rank_id+'/':'';
 for(const [label,file]of [['补充来源 JSON','capture_sources.json'],['前端调用明细','frontend_calls.csv'],['前端调用汇总','frontend_summary.csv'],['数据库 PMU','database_pmu.csv'],['数据库等待字段','database_task_wait.csv'],['数据库任务范围','database_task_groups.csv'],['专家记录','expert_records.csv']])link(root,label,prefix+file);
}
'''


def render(data, path):
    def esc(value):
        return html.escape(str(value if value is not None else '未提供'))
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    def ms(value):
        return None if value is None else round(value/1e6, 6)
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Profiling 补充来源</title><style>body{font:14px/1.7 system-ui,Microsoft YaHei,sans-serif;max-width:1440px;margin:32px auto;padding:0 24px;color:#192c45;background:#f3f6fb}section{background:white;border:1px solid #dbe4ef;border-radius:10px;padding:20px;margin:20px 0}table{border-collapse:collapse;width:100%;min-width:650px}th,td{text-align:left;border-bottom:1px solid #dbe4ef;padding:8px;overflow-wrap:anywhere}th{background:#edf3fa}.scroll{overflow:auto;max-height:550px}p{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:600;margin:12px 0}a{color:#2366c8;margin-right:16px}</style><h1>Profiling 补充来源</h1><p>'+esc(data['policy'])+'</p><p>本页不重新计算原报告的 Step 指标。保留来源、统计范围和未确认信息。</p><a href="capture_sources.json">完整来源索引 JSON</a>']
    for source in data['frontend_sources']:
        parts.append('<section><h2>前端进程调用（共享来源，仅展示一次）</h2><p>'+esc(source['source']['path'])+'</p><p>状态：'+esc(source['status'])+'；完整扫描事件数：'+str(source['event_count'])+'。无请求 / Step 关联。</p>')
        parts.append(table(['模块 / 函数','PID / TID','调用数','含子调用累计 ms','线程内并集 ms','平均 ms','最大 ms'], [[r['module']+'.'+r['function'],r['pid']+' / '+r['tid'],r['count'],ms(r['inclusive_sum_ns']),ms(r['thread_union_ns']),ms(r['mean_ns']),ms(r['max_ns'])] for r in source['rows']]))
        parts.append('<p>不同函数存在嵌套，不相加为总耗时。调用次数不等于请求数或输出 token 数。数值只代表本文件的观测窗口。</p></section>')
        parts.append('<details><summary>前端时间基准与 Trace 元数据</summary>'+table(['字段','原始值'],list(source.get('trace_metadata',{}).items()))+'<p>保留原始 ts/dur 和 baseTimeNanoseconds；尚未进行跨进程 / NPU 时钟校准。</p></details>')
    for profile in data['profiles']:
        i=profile['index'];parts.append('<section><h2>采集目录 '+str(i)+'</h2><p>'+esc(profile['profile'])+'</p>')
        for label,file in [('来源 JSON','capture_sources.json'),('前端调用 CSV','frontend_calls.csv'),('PMU CSV','database_pmu.csv'),('等待字段 CSV','database_task_wait.csv'),('专家记录 CSV','expert_records.csv')]:
            parts.append('<a href="'+str(i)+'/'+file+'">'+label+'</a>')
        for db in profile['databases']:
            parts.append('<details><summary>'+esc(db['kind'])+' · '+esc(db['status'])+'</summary><p>'+esc(db['source']['path'])+'</p>')
            parts.append(table(['数据表','原始行数','状态'],[[t['name'],t['row_count'],t['status']] for t in db['tables']]))
            parts.append('<h3>PMU 原始字段</h3><p>保留原单位；合计不是整卡利用率，不与 CSV 重复相加。</p>')
            parts.append(table(['字段','记录数','有效数','原值合计','最小','最大'],[[r['field'],r['record_count'],r['numeric_count'],r['raw_sum'],r['raw_min'],r['raw_max']] for r in db['pmu']]))
            parts.append('<h3>任务等待字段</h3><p>waitNs 的累计不是端到端延迟，也不等于可消除等待。</p>')
            parts.append(table(['算子','任务数','有效数','waitNs 合计 ms','waitNs 最大 ms'],[[r['name'],r['task_count'],r['valid_count'],ms(r['wait_ns_sum']),ms(r['wait_ns_max'])] for r in db['task_wait']]))
            parts.append('</details>')
        parts.append(table(['原始文件','状态','说明'],[[r['source']['path'],r['status'],r['reason']] for r in profile['raw_records']]))
        parts.append(table(['解析日志','行号','告警'],[[d['source']['path'],r['line'],r['message']] for d in profile['diagnostics'] for r in d['rows']]))
        parts.append('</section>')
    Path(path).write_text(''.join(parts)+'</html>',encoding='utf8')
