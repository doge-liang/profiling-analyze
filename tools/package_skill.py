"""Build a self-contained skill ZIP from an allowlist; never package local data."""
import ast
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile

SOURCE = Path(__file__).resolve().parents[1]
SKILL = SOURCE / '.github/skills/profiling-analyze'
EXCLUDED_DIRS = {'output', 'outputs', 'reports', 'data', '__pycache__', '.profiling-cache',
                 '.git', '.venv', 'venv', '.pytest_cache'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New release directory')
    args = parser.parse_args()
    RELEASE = args.output.resolve()
    STAGE = RELEASE / 'staging/profiling-analyze'
    version = json.loads((SKILL / 'agcpm.json').read_text(encoding='utf-8'))['version']
    skill_version = re.search(r"^  version: ['\"]([^'\"]+)['\"]", (SKILL / 'SKILL.md').read_text(encoding='utf-8'), re.M)
    module = ast.parse((SOURCE / 'profiling_analyze/__init__.py').read_text(encoding='utf-8'))
    module_version = next(ast.literal_eval(n.value) for n in module.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__version__' for t in n.targets))
    if not skill_version or not skill_version[1] == version == module_version:
        raise ValueError('Skill, package and analyzer versions must match')
    ARCHIVE = RELEASE / f'profiling-analyze-{version}.zip'
    if STAGE.exists() or ARCHIVE.exists():
        raise SystemExit('Release already exists; choose a new release directory.')
    mapping = {}
    for directory, target, suffixes in [
        (SKILL, Path('.'), {'.md', '.yaml', '.yml'}),
        (SOURCE / 'profiling_analyze', Path('profiling_analyze'), {'.py', '.html', '.css', '.js', '.json', '.ttf', '.woff', '.woff2'}),
        (SOURCE / 'configs', Path('configs'), {'.json'}),
        (SOURCE / 'tests', Path('tests'), {'.py'}),
        (SOURCE / 'benchmarks', Path('benchmarks'), {'.py'}),
    ]:
        for file in sorted(directory.rglob('*')):
            parts = file.relative_to(directory).parts
            excluded = any(part.lower() in EXCLUDED_DIRS or part.startswith('.test-artifacts-') for part in parts)
            if file.is_file() and not excluded and file.suffix in suffixes:
                mapping[file.resolve()] = target / file.relative_to(directory)
    mapping[(SOURCE / 'README.md').resolve()] = Path('README.md')
    for file in (SOURCE / 'profiling_analyze/vendor').rglob('LICENSE'):
        mapping[file.resolve()] = file.relative_to(SOURCE)
    # Every runtime file must be distributed; fail if a new asset type is missed.
    for file in (SOURCE / 'profiling_analyze').rglob('*'):
        if file.is_file() and '__pycache__' not in file.parts and file.suffix != '.pyc' and file.resolve() not in mapping:
            raise ValueError(f'Unpackaged runtime asset: {file.relative_to(SOURCE)}')
    mapping[(SKILL / 'agcpm.json').resolve()] = Path('agcpm.json')
    link_pattern = re.compile(r'(!?\[[^\]\n]*\]\()([^\s)]+)(\))')
    entries = []
    for source, relative in sorted(mapping.items(), key=lambda item: item[1].as_posix()):
        original = source.read_bytes()
        data = original
        if source.suffix == '.md':
            content = original.decode('utf-8')

            def rebase(match):
                url = match[2]
                if url.startswith(('#', 'https://', 'http://', 'mailto:')):
                    return match[0]
                path, marker, anchor = url.partition('#')
                resolved = (source.parent / path).resolve()
                if resolved not in mapping:
                    raise ValueError(f'Unpackaged reference: {source}: {url}')
                destination = os.path.relpath(mapping[resolved], relative.parent).replace('\\', '/')
                return match[1] + destination + marker + anchor + match[3]

            content = link_pattern.sub(rebase, content)
            content = content.replace('.github/skills/profiling-analyze/SKILL.md', 'SKILL.md')
            if relative == Path('SKILL.md'):
                content = content.replace(
                    'Skill 可能通过目录链接发现；在分析器仓库根运行命令，工作区若有 `profiling-analyze/` 子仓库则进入它。',
                    '发布包为自包含目录：以本文件所在目录为 Skill 根目录，分析代码 `profiling_analyze/` 与 `configs/` 均位于此处。在 Skill 根目录运行命令；用户输入与输出路径先按原工作目录解析为绝对路径。')
            if relative == Path('scripts/README.md'):
                content = content.replace(
                    '实现位于仓库根目录 `profiling_analyze` 包，不在 Skill 目录复制脚本。在仓库根目录执行',
                    '实现位于 Skill 根目录的 `profiling_analyze` 包，与 `configs/` 一同随发布包分发。在 Skill 根目录执行')
            data = content.encode('utf-8')
        elif source.suffix == '.py':
            ast.parse(data.decode('utf-8'), filename=str(relative))
        elif source.suffix == '.json':
            json.loads(data)
        destination = STAGE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        entries.append({'path': relative.as_posix(), 'bytes': len(data),
                        'sha256': digest(data), 'source': source.relative_to(SOURCE).as_posix(),
                        'source_sha256': digest(original), 'adapted_for_package': data != original})
    package = json.loads((STAGE / 'agcpm.json').read_text(encoding='utf-8'))
    assert package['name'] == STAGE.name and package['type'] == 'skill'
    assert re.fullmatch(r'\d+\.\d+\.\d+', package['version'])
    declared = set()
    for name in package['files']:
        target = (STAGE / name).resolve()
        assert target.is_relative_to(STAGE.resolve()) and target.exists(), name
        if target.is_file():
            declared.add(target.relative_to(STAGE.resolve()).as_posix())
        else:
            declared.update(p.relative_to(STAGE.resolve()).as_posix() for p in target.rglob('*') if p.is_file())
    assert declared == {entry['path'] for entry in entries}, 'Package file declaration does not match payload'
    # Check every local Markdown target against the final layout.
    for file in STAGE.rglob('*.md'):
        for match in link_pattern.finditer(file.read_text(encoding='utf-8')):
            url = match[2]
            if url.startswith(('#', 'https://', 'http://', 'mailto:')):
                continue
            target = (file.parent / url.split('#')[0]).resolve()
            assert target.is_relative_to(STAGE.resolve()) and target.is_file(), (file, url)
    with zipfile.ZipFile(ARCHIVE, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for entry in entries:
            info = zipfile.ZipInfo('profiling-analyze/' + entry['path'], date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (STAGE / entry['path']).read_bytes())
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert not any(part.lower() in EXCLUDED_DIRS or part.startswith('.test-artifacts-')
                       for name in archive.namelist() for part in name.split('/'))
        assert archive.testzip() is None
        archive.extractall(RELEASE / 'verification')
    extracted = RELEASE / 'verification/profiling-analyze'
    for entry in entries:
        assert digest((extracted / entry['path']).read_bytes()) == entry['sha256']
        assert digest((SOURCE / entry['source']).read_bytes()) == entry['source_sha256']
    sha = digest(ARCHIVE.read_bytes())
    (RELEASE / (ARCHIVE.name + '.sha256')).write_text(f'{sha}  {ARCHIVE.name}\n', encoding='ascii')
    manifest = {'name': 'profiling-analyze', 'version': version, 'archive': ARCHIVE.name, 'sha256': sha,
                'file_count': len(entries), 'archive_bytes': ARCHIVE.stat().st_size,
                'excluded': ['.git', 'raw profiling data', 'outputs', 'caches', 'virtual environments', 'test artifacts'],
                'files': entries}
    (RELEASE / 'package-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in manifest.items() if key != 'files'}, indent=2))


if __name__ == '__main__':
    main()
