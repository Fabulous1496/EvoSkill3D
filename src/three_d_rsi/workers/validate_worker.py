"""Trusted file-open check, separate from the generated program's interpreter."""
import json
import os
from pathlib import Path
import sys
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
sys.path.insert(0, '/runtime')
import bpy
bpy.context.preferences.filepaths.use_scripts_auto_execute = False
Path('/work/phase.json').write_text(json.dumps(dict(phase='loading')))
bpy.ops.wm.open_mainfile(filepath='/input/submission.blend', load_ui=False, use_scripts=False)
Path('/work/phase.json').write_text(json.dumps(dict(phase='validated')))
