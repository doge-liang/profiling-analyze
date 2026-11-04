"""Export existing offline reports without parsing traces or changing analysis."""
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

SCHEMA = 'profiling-report-package/3'
ATTACHMENTS = (
    'report_presentation.json', 'test_conditions.json', 'summary.json',
    'analysis_summary.json', 'report_validation.json', 'template_validation.json',
    'browser_validation.json', 'delivery_validation.json', 'naming_validation.json',
    'reproducibility.json', 'reproduction_validation.json', 'metadata_duplication.json',
    'run_parameters.md', 'hardware_specifications.json', 'hardware_update_validation.json',
    'mfu_estimates.json', 'mfu_validation.json',
)


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _stat(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def _inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f'Missing or outside-report dependency: {path}')
    return path


class _HTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.title = ''
        self._title = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'title':
            self._title = True
        for key in ('src', 'href', 'poster'):
            value = attrs.get(key)
            if value:
                required = key != 'href' or tag == 'link'
                self.references.append((value, required))

    def handle_endtag(self, tag):
        if tag == 'title':
            self._title = False

    def handle_data(self, data):
        if self._title:
            self.title += data


def _reference(root, owner, value, required):
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc:
        if required and parsed.scheme != 'data':
            raise ValueError(f'Offline runtime dependency is external: {value}')
        if parsed.netloc and not parsed.scheme:
            return None
        if parsed.scheme in ('http', 'https', 'mailto', 'data'):
            return None
        raise ValueError(f'Unsupported dependency URL: {value}')
    if not parsed.path:
        return None
    relative = unquote(parsed.path)
    if '\\' in relative or relative.startswith('/') or ':' in relative:
        raise ValueError(f'Dependency must be relative to the report: {value}')
    candidate = Path(os.path.abspath(owner.parent / relative))
    return _inside(root, candidate)


def _entry(source):
    source = Path(source).resolve()
    if source.is_file():
        if source.suffix.lower() != '.html':
            raise ValueError('Export input must be a report directory or HTML file')
        return source.parent, source
    if not source.is_dir():
        raise ValueError(f'Report directory not found: {source}')
    presentation = source / 'report_presentation.json'
    if presentation.is_file():
        name = json.loads(presentation.read_text(encoding='utf-8-sig')).get('filename')
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.html'):
            raise ValueError('Invalid report_presentation filename')
        return source, _inside(source, source / name)
    if (source / 'workload_report.html').is_file():
        return source, source / 'workload_report.html'
    pages = sorted(source.glob('*.html'))
    if len(pages) == 1:
        return source, pages[0]
    raise ValueError('Report HTML is ambiguous or missing; pass its explicit path')


def _collect(root, entry, mode):
    selected = {entry}
    if mode == 'full':
        selected.update(p for p in root.rglob('*') if p.is_file())
    else:
        selected.update(root / name for name in ATTACHMENTS if (root / name).is_file())
        for name in ('assets', 'data'):
            selected.update(p for p in (root / name).rglob('*') if p.is_file())
    # Include every locally linked attachment, stylesheet, font and image.
    # A directly linked large JSON/CSV is included even in sharing mode.
    pending = list(selected)
    checked = set()
    title = ''
    while pending:
        path = pending.pop()
        if path in checked:
            continue
        _inside(root, path)
        checked.add(path)
        refs = []
        if path.suffix.lower() == '.html':
            parser = _HTML()
            parser.feed(path.read_text(encoding='utf-8-sig'))
            refs = parser.references
            if path == entry:
                title = parser.title
        elif path.suffix.lower() == '.css':
            text = path.read_text(encoding='utf-8-sig')
            refs = [(a or b or c, True) for a, b, c in re.findall(
                r'''url\(\s*(?:"([^"]*)"|'([^']*)'|([^\s)]+))\s*\)''', text)]
            refs += [(a or b, True) for a, b in re.findall(r'''@import\s+(?:"([^"]+)"|'([^']+)')''', text)]
        for value, required in refs:
            target = _reference(root, path, value, required)
            if target is not None and target not in selected:
                selected.add(target)
                pending.append(target)
    # The device template loads Rank files dynamically; HTML references alone
    # cannot prove that all of those data files are present.
    overview = root / 'data/overview.js'
    rank_count = None
    if overview in selected:
        text = overview.read_text(encoding='utf-8-sig').strip()
        prefix = 'window.REPORT_DATA='
        if not text.startswith(prefix) or not text.endswith(';'):
            raise ValueError('Unsupported device overview data wrapper')
        data = json.loads(text[len(prefix):-1])
        ranks = data.get('ranks', [])
        rank_count = len(ranks)
        for rank in ranks:
            rid = str(rank['rank_id'])
            if not re.fullmatch(r'[A-Za-z0-9_-]+', rid):
                raise ValueError('Invalid Rank filename identifier')
            if root / f'data/rank-{rid}.js' not in selected:
                raise ValueError(f'Missing dynamically loaded Rank data: {rid}')
        audit_root = data.get('source_report', '.')
        if not isinstance(audit_root, str):
            raise ValueError('Invalid device overview audit source path')
        for target in ('report_validation.json',):
            dependency = _reference(root, entry, audit_root.rstrip('/') + '/' + target, False)
            selected.add(dependency)
    return sorted(selected), title or entry.stem, rank_count


def export_reports(inputs, output, *, mode='share'):
    """Build and verify a fresh ZIP; never upload or execute report JavaScript."""
    if mode not in ('share', 'full'):
        raise ValueError('Export mode must be share or full')
    output = Path(output).absolute()
    if output.suffix.lower() != '.zip' or not re.search(r'(^|[_-])profiling([_-]|$)', output.stem.lower()):
        raise ValueError('Export filename must include a profiling component and end with .zip')
    validation_path = output.with_suffix('.validation.json')
    if output.exists() or validation_path.exists():
        raise ValueError('Export output already exists; choose a fresh ZIP filename')
    if len(inputs) != 1:
        raise ValueError('Export exactly one report per ZIP; run export separately for each report')
    reports = [_entry(source) for source in inputs]
    if len(set(reports)) != len(reports):
        raise ValueError('Duplicate report input')
    resolved_output = output.resolve()
    for root, _ in reports:
        if resolved_output.is_relative_to(root):
            raise ValueError('Export output must be outside all report input directories')

    prefix = output.stem
    entries = []
    files = []
    for index, (root, entry) in enumerate(reports, 1):
        selected, title, rank_count = _collect(root, entry, mode)
        name = entry.name if re.search(r'(^|[_-])profiling([_-]|$)', entry.stem.lower()) else 'profiling_report.html'
        entries.append(dict(index=index, title=title, entry=name, rank_count=rank_count))
        for path in selected:
            archive_name = path.relative_to(root).as_posix()
            files.append((path, archive_name))
        if name != entry.name:
            files.append((entry, name))
    states = {path: _stat(path) for path, _ in files}
    names = [name.casefold() for _, name in files]
    if len(names) != len(set(names)):
        raise ValueError('Archive filenames collide on case-insensitive filesystems')

    readme = ('Profiling 报告打开说明\n\n1. 将本 ZIP 完整解压到独立文件夹。\n'
              f'2. 使用 Edge 或 Chrome 直接打开 {entries[0]["entry"]}。\n'
              '3. 请保留同目录中的 assets、data 和其他附件。\n\n'
              '不要直接在压缩包内打开 HTML，也不要单独移动 HTML。无需安装 Python。\n'
              + ('分享版包含页面依赖和所链接的核验附件；未链接的原始事件、CSV 和 report_data.json 默认省略。\n'
                 if mode == 'share' else '完整归档版包含所选报告目录的全部文件；不自动搜集目录外的原始采集。\n'))
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + prefix + '-', suffix='.partial', dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    manifest = dict(schema_version=SCHEMA, mode=mode, reports=entries, files=[])
    try:
        print(f'Exporting {len(reports)} report(s), {len(files)} files...', flush=True)
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
            z.writestr('打开说明.txt', readme.encode('utf-8-sig'))
            for path, name in files:
                if _stat(path) != states[path]:
                    raise ValueError(f'Report source changed before export: {path}')
                h = hashlib.sha256()
                size = 0
                with path.open('rb') as src, z.open(name, 'w', force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(4 * 1024 * 1024), b''):
                        dst.write(chunk)
                        h.update(chunk)
                        size += len(chunk)
                manifest['files'].append(dict(path=name, size_bytes=size, sha256=h.hexdigest()))
                if path.name.startswith('rank-'):
                    print('Packed ' + name, flush=True)
            z.writestr('package_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
        if any(_stat(path) != state for path, state in states.items()):
            raise ValueError('Report source changed during export')
        expected = {f['path']: f for f in manifest['files']}
        with zipfile.ZipFile(temporary) as z:
            for info in z.infolist():
                h = hashlib.sha256()
                with z.open(info) as src:
                    for chunk in iter(lambda: src.read(4 * 1024 * 1024), b''):
                        h.update(chunk)  # Reading through EOF also checks ZIP CRC.
                if info.filename in expected and h.hexdigest() != expected[info.filename]['sha256']:
                    raise ValueError('Archived content hash mismatch: ' + info.filename)
            count = len(z.infolist())
        result = dict(schema_version=SCHEMA, archive=str(output), mode=mode,
            report_count=len(reports), file_count=count, reports=entries,
            size_bytes=temporary.stat().st_size, sha256=_digest(temporary),
            crc_verified=True, archived_hashes_verified=True, local_references_verified=True,
            dynamic_rank_files_verified=True, source_stats_unchanged=True,
            browser_validation='not_run_by_export; source report browser records are retained when present')
        # Same-directory hard link publishes without replacing an existing ZIP.
        os.link(temporary, output)
        with validation_path.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return result
    except zipfile.BadZipFile as exc:
        raise ValueError('ZIP integrity validation failed') from exc
    finally:
        temporary.unlink(missing_ok=True)
