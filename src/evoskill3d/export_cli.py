"""Controller-side export of a trusted Blender submission in the fixed camera frame."""
import argparse
from pathlib import Path
import subprocess
import numpy as np

def export(gt,submission,output,blender='blender'):
    gt=Path(gt).resolve();submission=Path(submission).resolve();output=Path(output).resolve()
    if output.exists() or output.is_relative_to(gt.parent):
        raise ValueError('Use a fresh output directory outside the reference task')
    if submission.suffix.lower() not in {'.blend','.glb'} or not submission.is_file():
        raise ValueError('A standalone .blend or .glb submission is required')
    cameras=gt.parent/'public/cameras.json'
    if not cameras.is_file():raise ValueError('Missing reference cameras.json')
    with np.load(gt/'gt.npz',allow_pickle=False) as z:
        v=z['vertices_m'];center=(v.min(0)+v.max(0))/2
    helper=Path(__file__).with_name('blender_export.py')
    subprocess.run([str(blender),'--background','--factory-startup','--python',str(helper),'--',
        '--submission',str(submission),'--output',str(output),'--cameras',str(cameras),
        '--target-center',*map(str,center)],check=True)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt',required=True,type=Path)
    p.add_argument('--submission',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--blender',default='blender',help='Blender 5.0.1 executable')
    a=p.parse_args();export(a.gt,a.submission,a.output,a.blender)

if __name__=='__main__':main()
