"""Load the public rsi-gt-1.1 contract without legacy workspace adapters."""
import json
from pathlib import Path
import numpy as np
from .release import SCHEMAS, validate

def load(directory):
    directory=Path(directory)
    meta=json.loads((directory/'gt.json').read_text())
    if meta.get('schema_version') not in SCHEMAS:
        raise ValueError('This release requires rsi-gt-1.1 GT')
    with np.load(directory/'gt.npz',allow_pickle=False) as z:
        arrays={key:z[key] for key in z.files}
    validate(meta,arrays)
    return meta,arrays
