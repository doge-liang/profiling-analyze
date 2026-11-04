"""Render the caller-approved report layout from audited device-report artifacts."""
import json
from html import escape
import re
from pathlib import Path

from .device_template_data import export
from .device_mean_trace_html import MEAN_TRACE_JS
from .katex_assets import install_assets, browser_tags
from .report_presentation import build_presentation, from_report

TEMPLATES = Path(__file__).resolve().parent/'templates/device'


def render(report, directory, source_directory=None, *, analysis_scope='npu'):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    presentation = from_report(report, source_directory or directory)
    export(report, directory, source_directory, analysis_scope=analysis_scope)
    (directory/'report_presentation.json').write_text(json.dumps(presentation, ensure_ascii=False, indent=2), encoding='utf-8')
    return render_assets(directory, analysis_scope=analysis_scope)


def render_assets(directory, *, analysis_scope='npu'):
    if analysis_scope not in ('npu', 'host_npu'):
        raise ValueError('analysis_scope must be npu or host_npu')
    directory = Path(directory)
    assets = directory/'assets'; assets.mkdir(exist_ok=True)
    presentation_path = directory/'report_presentation.json'
    presentation = json.loads(presentation_path.read_text(encoding='utf-8')) if presentation_path.exists() else {}
    overview_path = directory/'data/overview.js'
    if overview_path.exists():
        overview = json.loads(overview_path.read_text(encoding='utf-8')[len('window.REPORT_DATA='):-1])
        presentation = build_presentation(overview['conditions'], overview['ranks'],
            presentation.get('capture_sessions', []), presentation.get('capture_time_issues', []))
        presentation_path.write_text(json.dumps(presentation, ensure_ascii=False, indent=2), encoding='utf-8')
    title = presentation.get('title') or '模型 Profiling 分析报告'
    install_assets(directory)
    style = '\n'.join((TEMPLATES/name).read_text(encoding='utf-8') for name in ('style.css', 'mock-approved.css', 'extra.css'))
    (assets/'report.css').write_text(style, encoding='utf-8')
    mean_js = MEAN_TRACE_JS.split('function meanTraceSummary(', 1)[1].split('function meanTraceSelected()', 1)[0]
    script = (TEMPLATES/'report.js').read_text(encoding='utf-8')
    script = script.replace('__ANALYSIS_SCOPE__', json.dumps(analysis_scope))
    script = script.replace('__REPORT_PRESENTATION__', json.dumps(presentation, ensure_ascii=True).replace('<', '\\u003c'))
    script = script.replace('__MEAN_TRACE__', 'function meanTraceSummary('+mean_js)
    script = script.replace('__RANGES__', (TEMPLATES/'ranges.js').read_text(encoding='utf-8'))
    script = script.replace('__CONTRIBUTION__', (TEMPLATES/'contribution.js').read_text(encoding='utf-8'))
    script = script.replace('__MFU__', (TEMPLATES/'mfu.js').read_text(encoding='utf-8'))
    script = script.replace('__PMU__', (TEMPLATES/'pmu.js').read_text(encoding='utf-8'))
    script = script.replace('__MULTI_RANK__', (TEMPLATES/'multi_rank.js').read_text(encoding='utf-8'))
    script = script.replace('__MULTI_RANK_HELPERS__', (TEMPLATES/'multi_rank_helpers.js').read_text(encoding='utf-8'))
    if re.search(r'__[A-Z_]+__', script): raise ValueError('Unresolved template placeholder')
    (assets/'report.js').write_text(script, encoding='utf-8')
    page = (TEMPLATES/'report.html').read_text(encoding='utf-8').replace('__KATEX__', browser_tags())
    page = page.replace('__REPORT_TITLE__', escape(title))
    if analysis_scope == 'npu':
        page, count = re.subn(r'<!--HOST_CARDS_START-->.*?<!--HOST_CARDS_END-->', '', page, flags=re.S)
        if count != 1: raise ValueError('Host template block missing or duplicated')
        page = page.replace('Host 与 NPU 阶段耗时', 'NPU 阶段耗时')
    else:
        page = page.replace('<!--HOST_CARDS_START-->', '').replace('<!--HOST_CARDS_END-->', '')
    filename = presentation.get('filename')
    if filename:
        if Path(filename).name != filename or not filename.endswith('.html'):
            raise ValueError('Report presentation filename must be a local HTML filename')
        (directory/filename).write_text(page, encoding='utf-8')
    return page


def analyze(source, output, *, analysis_scope='npu'):
    source, output = Path(source).resolve(), Path(output).resolve()
    folder = source.parent if source.is_file() else source
    path = source if source.is_file() else folder/'report_data.json'
    if output == folder or output in folder.parents or folder in output.parents:
        raise ValueError('Output must be separate from the existing report')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be absent or empty')
    report = json.loads(path.read_text(encoding='utf-8'))
    if not report.get('ranks') or any('cycles' not in r.get('stats', {}) for r in report['ranks']):
        raise ValueError('An audited device-report snapshot is required')
    if not report.get('validation', {}).get('checks_pass'):
        raise ValueError('Original report validation did not pass')
    html = render(report, output, folder, analysis_scope=analysis_scope)
    (output/'workload_report.html').write_text(html, encoding='utf-8')
    return report
