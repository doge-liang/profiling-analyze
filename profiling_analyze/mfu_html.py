"""Add formula estimates to the existing device UI without replacing its prose."""
from pathlib import Path
import re

TEMPLATES=Path(__file__).resolve().parent/'templates/device'
START='/* MFU_ESTIMATES_START */'
END='/* MFU_ESTIMATES_END */'


def upgrade_script(text, *, template=False):
    helper='__MFU__' if template else (TEMPLATES/'mfu.js').read_text(encoding='utf-8')
    block=START+'\n'+helper+'\n'+END+'\n'
    if START in text:
        text=re.sub(re.escape(START)+r'.*?'+re.escape(END)+r'\n?',lambda _:block,text,count=1,flags=re.S)
    else:
        if 'function completePair(' not in text:raise ValueError('Unsupported device page script')
        text=text.replace('function completePair(',block+'function completePair(',1)
    replacements=[
        ("metric('MFU','未测量','',D.missing.mfu)","metric('MFU 估算（矩阵部分）',mfuValue(sumMfu(a.map(x=>x.mfu))),'','Rank '+state.ovRank+'；'+mfuCoverage(sumMfu(a.map(x=>x.mfu))))"),
        ("'最小耗时（ms）','MFU']","'最小耗时（ms）','MFU 估算']"),
        ("`<span class=\"sub\">Step ${mn.ordinal}</span>`,'未测量']}","`<span class=\"sub\">Step ${mn.ordinal}</span>`,mfuValue(sumMfu(x.map(q=>q.mfu)))]}"),
        ("meanPhase(a);scenario();","meanPhase(a);scenario();mfuMethodology();"),
        ("memory_pipeline:meanMemory(calls)}}","memory_pipeline:meanMemory(calls),mfu:sumMfu(calls.map(c=>c.resources.mfu))}}"),
        ("),[1,2])+memoryTable(view)}","),[1,2])+memoryTable(view)+mfuScopeHtml(view.mfu)}"),
        ("components:times.map(()=>[0,0]),eid,line}","components:times.map(()=>[0,0]),eid,line,mfu:emptyMfu(),estimateKeys:[]}"),
        ("x.count+=count;x.total+=total;","const estimateKey=row[9]||'shape';if(!x.estimateKeys.includes(estimateKey))x.estimateKeys.push(estimateKey);addKernelMfu(x.mfu,currentRank.variants[id].mfu_estimates?.[estimateKey],count,total);x.count+=count;x.total+=total;"),
        ("'通信算子的通信量','MFU']","'通信算子的通信量','MFU 估算']"),
        ("v.category==='compute'?'未测量':'不适用']","operatorMfuCell(o)]"),
        ("innerHTML+=operatorMemory(o);","innerHTML+=operatorMemory(o)+operatorMfuDetails(o);"),
        ('<span>平均时延<b>${ms(view.duration_ns)} ms</b></span><span>同步通信',
         '<span>平均时延<b>${ms(view.duration_ns)} ms</b></span><span>MFU 估算<b>${mfuValue(view.mfu)}</b></span><span>同步通信'),
    ]
    for old,new in replacements:
        if new in text:
            # A replacement may contain its old anchor. Repeated refreshes must
            # neither redeclare variables nor accumulate estimator calls.
            if new.endswith(old):
                addition=new[:-len(old)]
                while addition+new in text:text=text.replace(addition+new,new)
            elif new.startswith(old):
                addition=new[len(old):]
                while new+addition in text:text=text.replace(new+addition,new)
        elif old in text:
            if text.count(old)!=1:raise ValueError('Ambiguous MFU UI anchor: '+old)
            text=text.replace(old,new)
        else:
            raise ValueError('Unsupported MFU UI anchor: '+old)
    return text


def upgrade_page(text):
    if 'id="mfu-methodology"' in text:return text
    marker='<details><summary>统计口径与数据来源</summary>'
    if marker not in text:raise ValueError('Device methodology anchor missing')
    return text.replace(marker,'<details><summary>MFU 估算公式与覆盖范围</summary><div class="detail-body" id="mfu-methodology"></div></details>'+marker,1)


def install(directory):
    folder=Path(directory);script=folder/'assets/report.js'
    script.write_text(upgrade_script(script.read_text(encoding='utf-8')),encoding='utf-8')
    for path in folder.glob('*.html'):
        text=path.read_text(encoding='utf-8')
        if 'id="overview-cards"' in text:path.write_text(upgrade_page(text),encoding='utf-8')
