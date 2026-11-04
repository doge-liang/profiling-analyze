"""Copy the pinned KaTeX browser distribution into an offline report."""
import base64
import hashlib
from pathlib import Path
import shutil

VERSION='0.19.1'
ASSET_DIRECTORY='assets/katex-'+VERSION
VENDOR=Path(__file__).resolve().parent/'vendor/katex'
INTEGRITY={
    'katex.min.js':'a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE',
    'katex.min.css':'WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG',
}


def install_assets(directory):
    for name,expected in INTEGRITY.items():
        value=base64.b64encode(hashlib.sha384((VENDOR/name).read_bytes()).digest()).decode()
        if value!=expected:raise ValueError('KaTeX asset integrity mismatch: '+name)
    destination=Path(directory)/ASSET_DIRECTORY
    for source in sorted(VENDOR.rglob('*')):
        if not source.is_file():continue
        target=destination/source.relative_to(VENDOR)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or target.read_bytes()!=source.read_bytes():shutil.copyfile(source,target)
    return destination


def browser_tags():
    return ('<link rel="stylesheet" href="'+ASSET_DIRECTORY+'/katex.min.css">'
            '<script src="'+ASSET_DIRECTORY+'/katex.min.js"></script>')
