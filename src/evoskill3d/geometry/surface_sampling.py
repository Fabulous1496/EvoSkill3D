"""Area-uniform sampling; no vertex-count or triangle-count density proxies."""
import numpy as np


def areas(vertices, faces):
    result = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), 250000):
        tri = vertices[faces[start:start + 250000]].astype(np.float64)
        result[start:start + len(tri)] = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    return result


def sample(vertices, faces, count, seed=42, face_areas=None):
    weights = areas(vertices, faces) if face_areas is None else face_areas
    total = weights.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError('No finite nonzero surface area')
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), size=count, p=weights / total)
    uv = rng.random((count, 2))
    u = np.sqrt(uv[:, 0]);v = uv[:, 1]
    tri = vertices[faces[selected]]
    points = (1-u[:, None])*tri[:, 0] + (u*(1-v))[:, None]*tri[:, 1] + (u*v)[:, None]*tri[:, 2]
    return points.astype(np.float64), selected
