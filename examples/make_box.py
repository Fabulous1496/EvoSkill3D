"""Make a simple prediction mesh; this is not a benchmark reference."""
import argparse
from pathlib import Path
import numpy as np
import trimesh
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args()
if a.output.exists():raise ValueError('Use a fresh output path')
a.output.parent.mkdir(parents=True,exist_ok=True)
m=trimesh.creation.box(extents=[1.,1.,1.])
np.savez_compressed(a.output,vertices=np.asarray(m.vertices),faces=np.asarray(m.faces))
