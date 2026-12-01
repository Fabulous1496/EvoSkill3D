"""Trusted bootstrap inside the sandbox. No evaluator/GT code is mounted."""
import sys
import os
# bpy's internal dependency-graph pools do not all honor OMP_NUM_THREADS.
# Set affinity before importing bpy so they observe the actual two-core budget.
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
print('RSI_CPU_AFFINITY='+str(sorted(os.sched_getaffinity(0))), flush=True)
sys.path.insert(0, '/runtime')
import random
import numpy as np
import bpy

random.seed(42)
np.random.seed(42)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.use_scripts_auto_execute = False
bpy.context.preferences.filepaths.save_version = 0
bpy.context.scene.unit_settings.system = 'METRIC'
bpy.context.scene.unit_settings.scale_length = 1.0
namespace = {'__name__': '__main__', '__file__': '/code.py'}
exec(compile(open('/code.py').read(), '/code.py', 'exec'), namespace)
bpy.context.scene.frame_set(1)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath='/work/prediction.blend')
