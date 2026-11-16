"""Build the interactive extrapolation report from the archived parser's JSON."""
import base64
from collections import Counter
import csv
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

from . import __version__
from .report_presentation import archive_report_stem, report_stem
from .extrapolation_operators import operator_evidence

ASSETS = Path(__file__).with_name('extrapolation_assets')
UPSTREAM_URL = 'https://github.com/hanyu-ux/ascend-ep-extrapolator'
REVIEWED_REVISION = '66d71bfb67813bb71e8707d80f63fab56430c9d4'
TOPICS = ['结果总览', '实测基线', '层与算子', '周期与阶段', '外推明细', '通信参考', '测试条件', '来源与复核']
METHOD_NAMES = {'method1':'方法一 · 跨节点份额外推','method2':'方法二 · 历史通信比值外推','method3':'沿用实测耗时'}
LABELS = {
    'source_model':'源模型结构','target_model':'目标模型结构','config':'部署与投机配置',
    'source':'源实测基线','aggregate':'汇总结果','per_rank':'逐 Rank 统计',
    'measurements':'源测量','rounds':'保留周期','layers':'逐层实测','components':'算子组件',
    'class_means':'分层算子参考均值','role_details':'主草稿层链与衔接',
    'source_partition':'源周期闭合账本','breakdown':'目标周期耗时构成',
    'target_stage_breakdowns':'目标层内阶段分解','stage_rows':'阶段与算子成本',
    'step_residuals':'主草稿切换与轮次尾部','layer_diagnostics':'逐层诊断',
    'swa_diagnostics':'SWA 内部阶段','captures':'采集来源与校验',
    'review':'复核记录','coverage':'测量覆盖','rank_selection':'源 Rank 选择依据',
    'comm_model':'通信外推参数','fits':'历史通信拟合','rows':'记录',
    'communication_reference':'历史通信参考','warnings':'测量边界','assumptions':'外推条件',
    'projection':'外推结果','layer_mean_methods':'外推方法','detail_rows':'算子增量',
    'operator_breakdown':'算子成本下钻','kernels':'源算子热点','pmu':'PMU 原值',
    'ledger':'设备周期账本','windows':'阶段窗口','summary':'阶段统计',
    'focus_diagnostics':'重点阶段诊断','source_sweeps':'源轮次与阶段变化',
    'failures':'解析失败记录','contract':'采样与统计口径','detail_tables':'完整证据附件',
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def load_report(path):
    document = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if document.get('schema_version') != 2 or not isinstance(document.get('cases'), list):
        raise ValueError('Expected schema_version=2 model_architecture_report.json')
    if not document['cases']:
        raise ValueError('The parser report has no successful cases')
    return document


def attach_declared_evidence(document,path):
    """Read only CSVs explicitly declared under this native report directory."""
    base=Path(path).resolve().parent
    tables=[]
    for name,value in (document.get('detail_tables') or {}).items():
        entry=dict(name=name,path=str(value),status='UNAVAILABLE',records=[])
        source=(base/str(value)).resolve()
        if not source.is_relative_to(base) or source.suffix.lower()!='.csv':
            entry['reason']='Declared evidence is outside the native report directory or is not CSV'
        elif not source.is_file():
            entry['reason']='Declared CSV attachment is absent'
        else:
            before=digest(source)
            with source.open(encoding='utf-8-sig',newline='') as stream:
                reader=csv.DictReader(stream)
                fields=reader.fieldnames or []
                if len(fields)!=len(set(fields)):
                    raise ValueError('Duplicate evidence CSV columns: '+str(source))
                entry['records']=list(reader)
            if digest(source)!=before:
                raise ValueError('Evidence CSV changed during reading: '+str(source))
            entry.update(status='AVAILABLE',sha256=before,record_count=len(entry['records']))
        tables.append(entry)
    if tables:
        document['evidence_tables']=tables
    return [{key:value for key,value in table.items() if key!='records'} for table in tables]


def normalize_cases(document):
    """Use the same source-selected Rank and recorded means as the native parser."""
    cases, unavailable = [], []
    for native in document['cases']:
        methods = {m['id']:m for m in native['projection']['layer_mean_methods']}
        source = methods.get('method1', {})
        classes = source.get('class_means') or []
        roles = {row['role']:row for row in source.get('role_details', [])}
        partition = source.get('source_partition') or {}
        config = native['config']
        required = {('main','HCA'),('main','CSA'),('draft','SWA')}
        if native['source_model'].get('num_hidden_layers')!=8 or config.get('draft_layers')!=3 or {(r['role'],r['attention']) for r in classes} != required or set(roles) != {'main','draft'} or not partition.get('closed'):
            unavailable.append(dict(case=native['name'],reason='Interactive adapter requires closed 8-main HCA/CSA + 3-draft SWA reference means. Full source evidence is retained below.'))
            continue
        selected_rank = (source.get('rank_selection') or {}).get('selected_rank') or source.get('source_rank') or source.get('selected_rank')
        base = partition['source_cycle_ms']
        if not isinstance(base, (int,float)) or not math.isfinite(base) or base <= 0:
            raise ValueError('Invalid source cycle for '+native['name'])
        types = {}
        for row in classes:
            key = 'SWA' if row['role'] == 'draft' else row['attention']
            types[key] = dict(role=row['role'],attention=row['attention'],wall=row['wall_ms'],
                gmm=row['routed_compute_ms'],dispatch=row['dispatch_ms'],combine=row['combine_ms'],
                reference_layers=row['reference_layers'],samples=row['samples'])
        target = native['target_model']
        counts = Counter(target['main']['compress_ratios'][:target['main']['num_hidden_layers']])
        canonical = dict(types=types,source_cycle=base,
            source_main_wall=roles['main']['source_layer_envelopes_ms'],
            source_draft_wall=roles['draft']['source_layer_envelopes_ms'],
            main_gap=roles['main']['source_gap_ms'],draft_gap=roles['draft']['source_gap_ms'],
            reference_gap=roles['main']['reference_gap_mean_ms'],residual=partition['residual_ms'])
        source_model = native['source_model']
        params = dict(source_k=source_model['num_experts_per_tok'],source_ep=config['base_ep'],
            source_experts=source_model['n_routed_experts'],ranks_per_node=config['ranks_per_node'],
            traffic_scope=config['traffic_scope'],target_ep=config['target_ep'],
            target_k=target['main']['num_experts_per_tok'],draft_k=target['draft']['num_experts_per_tok'],
            depth=target['main']['num_hidden_layers'],hca=counts[128],draft_layers=target['draft']['num_hidden_layers'],
            target_dp=config['target_dp'],target_devices=config['target_devices'],
            target_chips=config.get('target_chips_per_card',1),source_layers=source_model['num_hidden_layers'],
            source_counts={'HCA':sum(v==128 for v in source_model['compress_ratios'][:8]),
                           'CSA':sum(v==4 for v in source_model['compress_ratios'][:8]),'SWA':config['draft_layers']})
        native_methods = {key:dict(status=m.get('status'),reason='; '.join(m.get('reasons', [])),
            cycle=m.get('cycle_ms'),gmm=m.get('class_means'),communication=m.get('comm_model')) for key,m in methods.items()}
        cases.append(dict(id=native['name'],bs=config['bs'],s=config['draft_tokens'],
            neff=config['effective_tokens_per_round'],rank=selected_rank,
            methods=[canonical],params=params,native_methods=native_methods))
    return cases, unavailable


def topic_for(path):
    text='.'.join(path)
    if {'example', 'members', 'pmu', 'metrics', 'field_info', 'records'}.intersection(path):
        return 7
    if any(x in text for x in ('config','source_model','target_model')):
        return 6
    if 'communication_reference' in text or 'comm_model' in text:
        return 5
    if any(x in text for x in ('captures','review','failures','rank_selection','coverage','warnings','contract','detail_tables','evidence_tables')):
        return 7
    if 'projection' in text:
        return 4
    if any(x in text for x in ('layers','components','class_means','class_stats','swa_diagnostics','layer_diagnostics','kernels','pmu')):
        return 2
    if any(x in text for x in ('step_residuals','ledger','stage_rows','windows','source_partition','role_details')):
        return 3
    if 'source' in text or 'measurements' in text:
        return 1
    return 0


def semantic_snapshot(document):
    """Preserve every JSON field in named report tables, with expandable records."""
    sheets=[dict(name=name,rows=[],sections=[],columns=0,cells=0,populated=0) for name in TOPICS]
    blocks=[]
    field_count=0

    def scalar(value):
        return not isinstance(value,dict) and (not isinstance(value,list) or all(not isinstance(v,(dict,list)) for v in value))

    def cell(column,value):
        if value is None:
            return [column,None,'n',0]
        if isinstance(value,bool):
            return [column,'1' if value else '0','b',0]
        if isinstance(value,(int,float)):
            return [column,str(value),'n',0]
        return [column,json.dumps(value,ensure_ascii=False) if isinstance(value,list) else str(value),'inlineStr',0]

    def add_table(path,context,records,headers,source_path):
        nonlocal field_count
        if not records or not headers:
            return
        topic=topic_for(path)
        if 'path' in headers and 'sha256' in headers:
            topic=7
        sheet=sheets[topic]
        numbers=[]
        for record in records:
            number=len(sheet['rows'])+1
            values=[cell(i,record.get(key)) for i,key in enumerate(headers)]
            sheet['rows'].append([number,values])
            numbers.append(number)
            field_count+=sum(v[1] is not None for v in values)
        sheet['columns']=max(sheet['columns'],len(headers))
        labels=[[i,LABELS.get(key,key)] for i,key in enumerate(headers)]
        title=' · '.join(LABELS.get(key,key) for key in path[-2:]) or TOPICS[topic]
        priority=0 if path[-2:]==['source','aggregate'] else 1 if path[-2:]==['source','per_rank'] else 5
        blocks.append(dict(id='native-'+str(len(blocks)),sheet=topic,topic=topic,kind='table',priority=priority,
            title=title,case=context.get('case'),rank=context.get('rank'),method=context.get('method'),
            context={key:context[key] for key in ('role','attention','layer','round_id','operator') if key in context},
            source_path='/'+'/'.join(str(part).replace('~','~0').replace('/','~1') for part in source_path) if source_path else '',
            headers=labels,rows=numbers,notes=[],charts=[]))

    def visit(value,path,context,source_path):
        if isinstance(value,dict):
            context=dict(context)
            if isinstance(value.get('rank'),str):
                context['rank']=value['rank']
            if value.get('id') in ('method1','method2','method3'):
                context['method']=value['id']
            for key in ('role','attention','layer','round_id'):
                if value.get(key) is not None and scalar(value[key]):
                    context[key]=value[key]
            if 'kernels' in path and isinstance(value.get('name'),str):
                context['operator']=value['name']
            if value.get('kind')=='operator' and isinstance(value.get('label'),str):
                context['operator']=value['label']
            facts=[{'字段':key,'值':entry} for key,entry in value.items() if scalar(entry)]
            add_table(path,context,facts,['字段','值'],source_path)
            for key,entry in value.items():
                if not scalar(entry):
                    visit(entry,path+[key],context,source_path+(key,))
        elif isinstance(value,list):
            if value and all(isinstance(v,dict) for v in value):
                fields=list(dict.fromkeys(key for record in value for key,v in record.items() if scalar(v)))
                add_table(path,context,[{key:record.get(key) for key in fields} for record in value],fields,source_path)
                for index,record in enumerate(value):
                    child_context=dict(context)
                    if record.get('rank') is not None:
                        child_context['rank']=str(record['rank'])
                    if record.get('id') in ('method1','method2','method3'):
                        child_context['method']=record['id']
                    for key in ('role','attention','layer','round_id'):
                        if record.get(key) is not None and scalar(record[key]):
                            child_context[key]=record[key]
                    if 'kernels' in path and isinstance(record.get('name'),str):
                        child_context['operator']=record['name']
                    if record.get('kind')=='operator' and isinstance(record.get('label'),str):
                        child_context['operator']=record['label']
                    for key,entry in record.items():
                        if not scalar(entry):
                            visit(entry,path+[key],child_context,source_path+(index,key))
            else:
                for index,record in enumerate(value):
                    visit({'条目':index,'内容':record},path,context,source_path+(index,))

    for index,case in enumerate(document['cases']):
        visit(case,[],{'case':case['name']},('cases',index))
    visit({k:v for k,v in document.items() if k!='cases'},[],{},())
    for sheet in sheets:
        payload=dict(rows=sheet['rows'],links={},merges=[])
        sheet['packed']=base64.b64encode(gzip.compress(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode(),mtime=0)).decode()
        sheet['maxRow']=len(sheet['rows'])
        sheet['rows']=len(sheet['rows'])
    coverage=dict(sheet_count=len(sheets),chart_count=0,record_cells=field_count,populated_cells=field_count,cell_count=field_count)
    workbook=dict(sheets=sheets,charts=[],styles=[dict(format='',fill=None)],coverage=coverage)
    report=dict(topics=TOPICS,blocks=blocks,coverage=coverage)
    return workbook,report


def percentile(values,q):
    if not values:
        return None
    values=sorted(values)
    position=(len(values)-1)*q
    low=int(position)
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(position-low)


def comparison_summary(document):
    output=[]
    groups={}
    for case in document['cases']:
        periods=[]
        chains={'main':[],'draft':[]}
        intervals=[]
        for measured in case.get('measurements',[]):
            rounds=measured.get('rounds',[])
            periods.extend(c['duration_ms'] for c in rounds)
            for cycle in rounds:
                for role in chains:
                    layers=[l for l in cycle.get('layers',[]) if l['role']==role]
                    if layers:
                        chains[role].append((max(int(l['end_ns']) for l in layers)-min(int(l['start_ns']) for l in layers))/1e6)
            intervals.extend((int(right['start_ns'])-int(left['start_ns']))/1e6 for left,right in zip(rounds,rounds[1:]))
        config=case['config']
        if periods:
            signature=json.dumps(dict(model=case['source_model'],settings={key:config.get(key) for key in
                ('base_ep','source_dp','source_devices','source_chips_per_card','ranks_per_node','traffic_scope','trim_rounds','with_stack')},
                hardware={key:(config.get('hardware') or {}).get(key) for key in ('name','cube_core_count','vector_core_count','hbm_capacity_gb')},
                software={key:(config.get('software') or {}).get(key) for key in ('inference_engine','vllm','vllm_ascend','cann','torch','torch_npu')},
                ranks=[m['rank'] for m in case.get('measurements',[])]),sort_keys=True,ensure_ascii=False)
            group=groups.setdefault(signature,len(groups)+1)
            scope=f"源 EP{config['base_ep']} / DP{config['source_dp']} / {config['source_devices']}物理卡 / 每卡{config.get('source_chips_per_card',1)}逻辑NPU / trim={config.get('trim_rounds')}"
            api=config.get('api_server_count')
            api=api if type(api) is int and api>0 else None
            output.append(dict(case=case['name'],case_name=case['name'],batch_per_dp=config['bs'],
                speculative_candidates=config['draft_tokens'],api_server_count=api,
                comparison_group=group,comparison_scope=scope,complete_local_cycles=len(periods),mean_cycle_ms=statistics.fmean(periods),
                p50_cycle_ms=percentile(periods,.5),p95_cycle_ms=percentile(periods,.95),
                mean_main_chain_ms=statistics.fmean(chains['main']) if chains['main'] else None,
                mean_draft_chain_ms=statistics.fmean(chains['draft']) if chains['draft'] else None,
                mean_adjacent_main_hc_interval_ms=statistics.fmean(intervals) if intervals else None))
    return {'cases':output,'scope':'retained independent local HC cycles; configured trimming; layer-chain spans, not Python forwards'}


def _inline_katex():
    directory=Path(__file__).with_name('vendor')/'katex'
    css=(directory/'katex.min.css').read_text(encoding='utf-8')
    def font(match):
        name=re.search(r'url\(fonts/([^\)]+\.woff2)\)',match[0])[1]
        content=base64.b64encode((directory/'fonts'/name).read_bytes()).decode()
        return f'src:url(data:font/woff2;base64,{content}) format("woff2")'
    css=re.sub(r'src:[^}]+?(?=\})',font,css)
    script=(directory/'katex.min.js').read_text(encoding='utf-8').replace('</','<\\/')
    license_text=(directory/'LICENSE').read_text(encoding='utf-8')
    return css,'<!-- KaTeX, MIT\n'+license_text+'\n--><script>'+script+'</script>'


def extrapolation_presentation(document):
    archives=[]
    for case in document['cases']:
        config=case['config']
        conditions=config.get('source_conditions') or {'case':config}
        archive=archive_report_stem(conditions)
        if archive:
            archives.append(archive)
    if len(document['cases'])==1 and archives:
        stem=report_stem(archives[0]+'_ext')
    else:
        cases=document['cases']
        batches=sorted({case['config']['bs'] for case in cases})
        steps=sorted({case['config']['draft_tokens'] for case in cases})
        source_eps=sorted({case['config']['base_ep'] for case in cases})
        target_eps=sorted({case['config']['target_ep'] for case in cases})
        api_values=[case['config'].get('api_server_count') for case in cases]
        api_tag='_api'+'-'.join(map(str,sorted(set(api_values)))) if all(type(value) is int and value>0 for value in api_values) else ''
        acceptance_tag=''
        acceptance_rates={case['config'].get('acceptance') for case in cases}
        if len(acceptance_rates)==1:
            rate=next(iter(acceptance_rates))
            if type(rate) in (int,float) and math.isfinite(rate):
                acceptance_tag='_accrate'+format(rate,'g')
        models={re.split(r'_e\d+_', name, maxsplit=1, flags=re.I)[0] for name in archives}
        model=next(iter(models)) if len(models)==1 else 'model'
        batch_tag=str(batches[0]) if len(batches)==1 else str(batches[0])+'-'+str(batches[-1])
        stem=report_stem(model+'_bs'+batch_tag+'_s'+'-'.join(map(str,steps))+api_tag+acceptance_tag+
            '_ep'+'-'.join(map(str,source_eps))+'-'+ '-'.join(map(str,target_eps))+'_ext')
    return dict(filename=stem+'.html',zip_filename=stem+'.zip',source_archives=archives,
        naming_basis='source archive identity and explicit batch/speculation/EP configuration')


def render_report(input_path,output,title=None):
    input_path,output=Path(input_path).resolve(),Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be absent or empty')
    if output==input_path or output in input_path.parents:
        raise ValueError('Report input must be outside output')
    document=load_report(input_path)
    attachments=attach_declared_evidence(document,input_path)
    cases,unavailable=normalize_cases(document)
    workbook,report=semantic_snapshot(document)
    ranks=list(dict.fromkeys(str(capture['rank']) for case in document['cases'] for capture in case.get('captures',[])))
    archives=[dict(path=case['config']['profiling_archive'],sha256=case['config'].get('source_archive_sha256'))
              for case in document['cases'] if case['config'].get('profiling_archive')]
    data=dict(cases=cases,case_names=[c['name'] for c in document['cases']],ranks=ranks,batch=comparison_summary(document),unavailable_cases=unavailable,
        communication_reference=(document.get('communication_reference') or {}).get('rows',[]),
        operators=operator_evidence(document,cases),
        source=dict(path=str(input_path),sha256=digest(input_path),
            archive_roots=list(dict.fromkeys(str(Path(item['path']).parent) for item in archives)),archives=archives,
            kind=document.get('source_kind'),parser_version=document.get('profile_version'),
            failed_cases=len(document.get('failures',[])),
            captures=sum(len(case.get('captures',[])) for case in document['cases']),
            cycles=sum(len(measured.get('rounds',[])) for case in document['cases'] for measured in case.get('measurements',[]))),version=__version__)
    encode=lambda value:json.dumps(value,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template=(ASSETS/'report.html').read_text(encoding='utf-8')
    template=template.replace('<!--__REPORT_SECTION__-->',(ASSETS/'report_section.html').read_text(encoding='utf-8'))
    template=template.replace('/*__WORKBOOK_CSS__*/',(ASSETS/'report_ui.css').read_text(encoding='utf-8'))
    if title:
        template=template.replace('模型外推与 Profiling 分析报告',html.escape(title))
    packed_report=base64.b64encode(gzip.compress(encode(report).encode('utf-8'),mtime=0)).decode('ascii')
    scripts=['(async function initializeExtrapolationReport(){',
        'const DATA='+encode(data)+';const WORKBOOK='+encode(workbook)+';',
        "const reportBytes=Uint8Array.from(atob('"+packed_report+"'),character=>character.charCodeAt(0));",
        "const REPORT=JSON.parse(await new Response(new Blob([reportBytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());"]
    scripts.extend((ASSETS/name).read_text(encoding='utf-8') for name in ('calculator.js','native_calculator.js','operator_ui.js','trend_ui.js','math_ui.js','report_ui.js','navigation.js','bootstrap.js'))
    scripts.append("})().catch(error=>{const message=document.createElement('p');message.className='error';message.textContent='报告加载失败 '+error.message;document.querySelector('main').prepend(message);});")
    css,katex=_inline_katex()
    page=template.replace('</style>',css+'\n</style>',1).replace('<script>',katex+'\n<script>',1)
    page=page.replace('/*__SCRIPT__*/','\n'.join(scripts))
    output.mkdir(parents=True,exist_ok=True)
    presentation=extrapolation_presentation(document)
    destination=output/presentation['filename']
    temporary=destination.with_suffix('.html.tmp')
    temporary.write_text(page,encoding='utf-8')
    temporary.replace(destination)
    (output/'workload_report.html').write_text(page,encoding='utf-8')
    (output/'report_presentation.json').write_text(json.dumps(presentation,ensure_ascii=False,indent=2),encoding='utf-8')
    validation=dict(schema='profiling-extrapolation-report/1',source=data['source'],
        cases=len(document['cases']),interactive_cases=len(cases),unavailable_cases=unavailable,
        source_fields=report['coverage']['record_cells'],native_failures=document.get('failures',[]),
        attachments=attachments,report_filename=destination.name,report_sha256=digest(destination),browser_validation='not_run_by_cli')
    (output/'report_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'extrapolation_inputs.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(dict(cases=[dict(name=c['name'],config=c['config'],methods=[{k:m.get(k) for k in ('id','status','cycle_ms','selected_rank','tpot_ms','per_device_tokens_s')} for m in c['projection']['layer_mean_methods']]) for c in document['cases']]),ensure_ascii=False,indent=2),encoding='utf-8')
    return validation


def source_scope_snapshot(config,base):
    """Verify a declared current-archive scope independently of extraction caches."""
    scope=config.get('source_scope')
    if scope is None:
        return None
    root=(base/str(scope['root'])).resolve()
    archives=scope.get('archives',[])
    if not root.is_dir() or not archives:
        raise ValueError('Declared source archive scope is missing or empty')
    expected={(base/str(item['path'])).resolve() for item in archives}
    if scope.get('selection')=='all_archives':
        actual={path.resolve() for path in root.glob(scope.get('pattern','*.tar.gz')) if path.is_file()}
        if actual!=expected:
            raise ValueError('Current source archive inventory changed; rebuild the cases manifest')
    if len(expected)!=len(archives) or {item['case'] for item in archives}!={case['name'] for case in config['cases']}:
        raise ValueError('Source archive inventory and selected cases disagree')
    verified=[]
    by_case={case['name']:case for case in config['cases']}
    for item in archives:
        path=(base/str(item['path'])).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path)!=item['sha256']:
            raise ValueError('Current source archive is unavailable or changed: '+str(path))
        declared=by_case[item['case']].get('profiling_archive')
        if declared is None or (base/str(declared)).resolve()!=path:
            raise ValueError('Case is not bound to its current source archive: '+item['case'])
        verified.append(dict(case=item['case'],path=str(path),sha256=item['sha256']))
    return dict(root=str(root),selection=scope.get('selection'),archives=verified)


def run_cases(cases_path,engine_root,output,workers=1,parallel='case',reference=None,title=None):
    cases_path,engine_root,output=Path(cases_path).resolve(),Path(engine_root).resolve(),Path(output).resolve()
    if not (engine_root/'profile_ep128.py').is_file():
        raise ValueError('Archived parser not found: '+str(engine_root/'profile_ep128.py'))
    if type(workers) is not int or workers<1:
        raise ValueError('workers must be a positive integer')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be absent or empty')
    config=json.loads(cases_path.read_text(encoding='utf-8-sig'))
    if config.get('schema_version')!=2:
        raise ValueError('Use the archived parser schema_version=2 cases manifest')
    source_scope=source_scope_snapshot(config,cases_path.parent)
    # Respect each explicitly named raw input directory; config files can share a work root with outputs.
    for case in config.get('cases',[]):
        entries=[case['path']] if case.get('path') else []
        entries += [v['path'] for v in case.get('inputs',[]) if isinstance(v,dict) and 'path' in v]
        for value in entries:
            path=(cases_path.parent/str(value)).resolve()
            if path.is_dir() and (path==output or path in output.parents or output in path.parents):
                raise ValueError('Output overlaps a raw input directory: '+str(path))
    output.mkdir(parents=True,exist_ok=True)
    native=output/'native'
    command=[sys.executable,'-X','utf8',str(engine_root/'profile_ep128.py'),str(cases_path),'--out',str(native),'--workers',str(workers),'--parallel',parallel]
    if reference is not None:
        command += ['--comm-reference',str(Path(reference).resolve())]
    manifest_hash=digest(cases_path)
    engine_hashes={name:digest(engine_root/name) for name in ('profile_ep128.py','build_ep128_leadership_excel.py','ep128_xlsx_writer.py') if (engine_root/name).is_file()}
    reference_path=Path(reference).resolve() if reference is not None else ((cases_path.parent/str(config['communication_reference'])).resolve() if config.get('communication_reference') else engine_root/'ep_comm_reference_20261028/raw.csv')
    reference_hash=digest(reference_path) if reference_path.is_file() else None
    with (output/'analysis.log').open('w',encoding='utf-8') as log:
        process=subprocess.run(command,cwd=engine_root,stdout=log,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    provenance=dict(repository=UPSTREAM_URL,reviewed_revision=REVIEWED_REVISION,
        engine_files=engine_hashes,cases=dict(path=str(cases_path),sha256=manifest_hash),
        communication_reference=dict(path=str(reference_path),sha256=reference_hash),source_scope=source_scope,command=command,exit_code=process.returncode)
    (output/'analysis_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    native_report=native/'model_architecture_report.json'
    if process.returncode and (process.returncode!=1 or not native_report.is_file()):
        raise ValueError('Archived parser failed; inspect '+str(output/'analysis.log'))
    if digest(cases_path)!=manifest_hash or any(digest(engine_root/name)!=value for name,value in engine_hashes.items()):
        raise ValueError('Manifest or parser source changed during analysis; final report was not generated')
    if reference_hash is not None and digest(reference_path)!=reference_hash:
        raise ValueError('Communication reference changed during analysis; final report was not generated')
    if source_scope_snapshot(config,cases_path.parent)!=source_scope:
        raise ValueError('Current source archive scope changed during analysis')
    result=render_report(native_report,output/'report',title)
    return dict(output=str(output/'report'/result['report_filename']),
        status='PARTIAL' if process.returncode else 'COMPLETE',parser_exit_code=process.returncode,validation=result)
