"""Strict cache validation; never accept self-reported submission measurements."""
import zipfile
from pathlib import Path
import numpy as np
from three_d_rsi.geometry.surface_sampling import areas


class InvalidSubmission(ValueError):pass


def validate_mesh(vertices,faces):
    v=np.asarray(vertices);f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or len(v)==0:raise InvalidSubmission('vertices must be nonempty N x 3')
    if v.dtype.kind not in 'fiu' or not np.isfinite(v).all():raise InvalidSubmission('Non-numeric or nonfinite vertices')
    if f.ndim!=2 or f.shape[1]!=3 or len(f)==0:raise InvalidSubmission('faces must be nonempty M x 3 triangles')
    if f.dtype.kind not in 'iu':raise InvalidSubmission('Face indices must have integer dtype')
    if f.min()<0 or f.max()>=len(v):raise InvalidSubmission('Face index outside vertex array')
    weights=areas(v,f)
    if not np.isfinite(weights).all() or weights.sum()<=0:raise InvalidSubmission('No finite nonzero surface area')
    # Preserve all vertices for bbox parity with Blender, but sample only valid surface faces.
    valid=weights>0
    return dict(vertices=np.asarray(v,dtype=np.float64),faces=f[valid],face_areas=weights[valid],
                excluded_degenerate_faces=int((~valid).sum()))


def load_mesh(path,max_vertices=20000000,max_faces=80000000):
    path=Path(path)
    try:
        with np.load(path,allow_pickle=False) as cache:
            if {'vertices_m','triangles'}<=set(cache.files):
                v=cache['vertices_m'];f=cache['triangles']
            elif {'vertices','faces'}<=set(cache.files):
                v=cache['vertices'];f=cache['faces']
            else:raise InvalidSubmission('Missing mesh arrays')
            if len(v)>max_vertices or len(f)>max_faces:raise InvalidSubmission('Mesh resource budget exceeded')
            return validate_mesh(v,f)
    except InvalidSubmission:raise
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile) as exc:
        raise InvalidSubmission('Unreadable mesh cache: '+str(exc)) from exc


def global_metadata(mesh):
    v=mesh['vertices'];lo=v.min(0);hi=v.max(0)
    return dict(bbox_min=lo.tolist(),bbox_max=hi.tolist(),center=((lo+hi)/2).tolist(),dimensions=(hi-lo).tolist(),parts=[])
