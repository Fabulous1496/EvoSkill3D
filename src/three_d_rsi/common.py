import hashlib
import json
from pathlib import Path
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
if not (PROJECT / 'configs').is_dir() and (Path(__file__).parent / 'configs').is_dir():
    # Standalone release wheels carry their frozen configs as package data.
    PROJECT = Path(__file__).parent


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Independent preview publishers can finish simultaneously; never share a .tmp name.
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)



def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
