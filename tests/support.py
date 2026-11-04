from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
import shutil


@contextmanager
def scratch_directory():
    path = Path(__file__).resolve().parents[1] / (".test-artifacts-" + uuid4().hex)
    path.mkdir(parents=True)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path)
