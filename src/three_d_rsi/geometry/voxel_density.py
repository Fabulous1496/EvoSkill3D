import numpy as np


def density_overlap(gt, pred, stable, p90, voxel_size, outside_area_m2=0.0):
    """Soft IoU of surface-area density on the frozen GT grid, not solid-volume IoU.

    The global union includes all predicted surface area outside the grid.
    The local score restricts both fields to reliable GT P90 voxels only.
    """
    gt=np.asarray(gt,dtype=np.float64);pred=np.asarray(pred,dtype=np.float64)
    stable=np.asarray(stable,dtype=bool)
    if gt.shape!=pred.shape or stable.shape!=gt.shape:raise ValueError('Density grid shape mismatch')
    if not np.isfinite(gt).all() or not np.isfinite(pred).all() or (gt<0).any() or (pred<0).any():raise ValueError('Invalid density values')
    if not np.isfinite(voxel_size) or voxel_size<=0 or not np.isfinite(outside_area_m2) or outside_area_m2<0 or not np.isfinite(p90):raise ValueError('Invalid density overlap metadata')
    if gt.sum()<=0:raise ValueError('GT density field has no surface area')
    # Convert to area before adding outside area, preserving the physical units.
    intersection=np.minimum(gt,pred)*voxel_size**3
    union=np.maximum(gt,pred)*voxel_size**3
    result=dict(density_iou=float(intersection.sum()/(union.sum()+outside_area_m2)))
    high=stable & (gt>0) & (gt>=p90)
    if high.any():
        result.update(high_density_iou=float(intersection[high].sum()/union[high].sum()),
                      high_density_voxel_count=int(high.sum()))
    return result


def grid_spec(lower, upper, resolution):
    extent = float(np.max(upper - lower))
    if extent <= 0:
        raise ValueError('Zero bounding-box extent')
    h = extent * (1 + 2e-6) / resolution
    return np.asarray(lower, dtype=np.float64) - extent*1e-6, h


def indices(points, origin, h, n):
    idx = np.floor((points - origin) / h).astype(np.int64)
    valid = np.all((idx >= 0) & (idx < n), axis=1)
    return np.ravel_multi_index(idx[valid].T, (n,n,n)), valid


def map_density(points, area, origin, h, n, min_count=5):
    flat, valid = indices(points, origin, h, n)
    counts = np.bincount(flat, minlength=n**3).reshape(n,n,n)
    estimated_area = counts * (area / len(points))
    density = estimated_area / h**3
    stable = counts >= min_count
    occupied = density[counts > 0]
    reliable = density[stable]
    return dict(counts=counts.astype(np.int32), estimated_area=estimated_area.astype(np.float64),
                density=density.astype(np.float64), origin=np.asarray(origin), voxel_size=np.array(h),
                resolution=np.array(n), p75=np.array(np.percentile(occupied,75) if len(occupied) else 0),
                p90=np.array(np.percentile(reliable,90) if len(reliable) else 0),
                stable=stable, outside_fraction=np.array(1-valid.mean()))


def enhanced_samples(pool, density, count, seed, lam=2.0):
    n = int(density['resolution']);h = float(density['voxel_size'])
    flat, valid = indices(pool, density['origin'], h, n)
    assert valid.all()
    rho = density['density'].ravel()[flat]
    stable = density['stable'].ravel()[flat]
    reliable = density['density'][density['stable']]
    p75 = np.percentile(reliable,75) if len(reliable) else 0
    p90 = float(density['p90'])
    importance = np.clip((rho-p75)/max(p90-p75,np.finfo(float).eps),0,1)*stable
    weights = 1 + lam*importance
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(pool), count, replace=True, p=weights/weights.sum())
    return pool[selected], dict(method='importance_resampling_from_area_uniform_pool', pool_size=len(pool),
                                maximum_area_weight=1+lam, sampling_seed=seed)
