"""Exact point-to-triangle search with cached bounds and near-first traversal.

The narrow phase is supplied by the evaluator, so its distance arithmetic stays
unchanged. Bounds only discard nodes which cannot improve the current answer.
Equal-distance answers use the legacy query to preserve its face selection.
"""
import numpy as np
from scipy.spatial import cKDTree


class TriangleBVH:
    def __init__(self, vertices, faces, closest, fallback, leaf_size=16):
        self.triangles = np.asarray(vertices, dtype=float)[faces]
        self.closest = closest
        self.fallback = fallback
        self.leaf_size = leaf_size
        low = self.triangles.min(axis=1)
        high = self.triangles.max(axis=1)
        centers = (low + high) * .5
        self.order = np.arange(len(faces))
        bounds_low, bounds_high, left, right, starts, counts = [], [], [], [], [], []
        self.depth = 0

        def build(start, end, depth):
            node = len(left)
            ids = self.order[start:end]
            bounds_low.append(low[ids].min(axis=0))
            bounds_high.append(high[ids].max(axis=0))
            left.append(-1); right.append(-1); starts.append(start); counts.append(end-start)
            self.depth = max(self.depth, depth)
            if end-start > leaf_size:
                axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
                middle = (end-start)//2
                self.order[start:end] = ids[np.argpartition(centers[ids, axis], middle)]
                left[node] = build(start, start+middle, depth+1)
                right[node] = build(start+middle, end, depth+1)
            return node

        build(0, len(faces), 0)
        self.low, self.high = np.asarray(bounds_low), np.asarray(bounds_high)
        self.left, self.right = np.asarray(left), np.asarray(right)
        self.starts, self.counts = np.asarray(starts), np.asarray(counts)
        referenced, inverse = np.unique(faces, return_inverse=True)
        first = np.full(len(referenced), len(faces), dtype=np.int64)
        np.minimum.at(first, inverse, np.repeat(np.arange(len(faces)), 3))
        self.vertex_tree = cKDTree(np.asarray(vertices)[referenced])
        self.vertex_face = first
        self.coordinate_scale = float(np.max(np.abs(self.triangles)))

    def lower_bound(self, points, nodes):
        delta = np.maximum(np.maximum(self.low[nodes]-points, points-self.high[nodes]), 0.)
        return np.sum(delta*delta, axis=1)

    def nearest(self, points, packet=1024, preserve_face=True, preserve_point=True):
        points = np.asarray(points, dtype=float)
        if not len(points):
            return np.empty((0, 3)), np.empty(0), np.empty(0, dtype=int)
        batches = [self._packet(points[start:start+packet], preserve_face, preserve_point) for start in range(0, len(points), packet)]
        return tuple(np.concatenate([batch[k] for batch in batches]) for k in range(3))

    def _packet(self, points, preserve_face, preserve_point):
        n = len(points)
        best_face = self.vertex_face[self.vertex_tree.query(points)[1]]
        best_point = self.closest(self.triangles[best_face], points)
        best_dist = np.sum((best_point-points)**2, axis=1)
        ambiguous = np.zeros(n, dtype=bool)
        point_ambiguous = np.zeros(n, dtype=bool)
        # Account conservatively for roundoff in subtraction and squared bounds.
        scale = np.maximum(np.max(np.abs(points), axis=1), self.coordinate_scale)
        slack = 128*np.finfo(float).eps*np.maximum(scale*scale, np.finfo(float).tiny)
        stack = np.empty((n, self.depth+2), dtype=np.int64)
        stack[:, 0] = 0
        size = np.ones(n, dtype=np.int64)
        offsets = np.arange(self.leaf_size)
        while np.any(size):
            rows = np.flatnonzero(size)
            size[rows] -= 1
            nodes = stack[rows, size[rows]]
            keep = self.lower_bound(points[rows], nodes) <= best_dist[rows]+slack[rows]
            rows, nodes = rows[keep], nodes[keep]
            is_leaf = self.left[nodes] < 0
            leaf_rows, leaf_nodes = rows[is_leaf], nodes[is_leaf]
            if len(leaf_rows):
                valid = offsets[None, :] < self.counts[leaf_nodes, None]
                positions = self.starts[leaf_nodes, None]+np.minimum(offsets[None, :], self.counts[leaf_nodes, None]-1)
                ids = self.order[positions]
                repeated = np.repeat(points[leaf_rows], self.leaf_size, axis=0)
                closest = self.closest(self.triangles[ids.ravel()], repeated).reshape(-1, self.leaf_size, 3)
                distance = np.sum((closest-points[leaf_rows, None, :])**2, axis=2)
                distance[~valid] = np.inf
                selected = np.argmin(distance, axis=1)
                local_rows = np.arange(len(leaf_rows))
                candidate_dist = distance[local_rows, selected]
                candidate_face = ids[local_rows, selected]
                ties = np.sum((distance == candidate_dist[:, None]) & valid, axis=1) > 1
                candidate_point = closest[local_rows, selected]
                point_ties = np.any((distance == candidate_dist[:, None]) & valid & np.any(closest != candidate_point[:, None, :], axis=2), axis=1)
                better = candidate_dist < best_dist[leaf_rows]
                equal = candidate_dist == best_dist[leaf_rows]
                ambiguous[leaf_rows[better]] = ties[better]
                ambiguous[leaf_rows[equal]] |= ties[equal] | (candidate_face[equal] != best_face[leaf_rows[equal]])
                point_ambiguous[leaf_rows[better]] = point_ties[better]
                point_ambiguous[leaf_rows[equal]] |= point_ties[equal] | np.any(candidate_point[equal] != best_point[leaf_rows[equal]], axis=1)
                changed = leaf_rows[better]
                best_dist[changed] = candidate_dist[better]
                best_face[changed] = candidate_face[better]
                best_point[changed] = closest[local_rows[better], selected[better]]
            rows, nodes = rows[~is_leaf], nodes[~is_leaf]
            if len(rows):
                left, right = self.left[nodes], self.right[nodes]
                ld, rd = self.lower_bound(points[rows], left), self.lower_bound(points[rows], right)
                swap = ld > rd
                near, far = np.where(swap, right, left), np.where(swap, left, right)
                near_dist, far_dist = np.minimum(ld, rd), np.maximum(ld, rd)
                # Far is pushed first, so the near subtree can tighten the bound.
                for child, distance in [(far, far_dist), (near, near_dist)]:
                    good = distance <= best_dist[rows]+slack[rows]
                    chosen = rows[good]
                    stack[chosen, size[chosen]] = child[good]
                    size[chosen] += 1
        resolve = ambiguous if preserve_face else point_ambiguous if preserve_point else np.zeros(n, dtype=bool)
        result_distance = np.sqrt(best_dist)
        if np.any(resolve):
            closest, distance, face = self.fallback(points[resolve])
            best_point[resolve] = closest
            result_distance[resolve] = distance
            best_face[resolve] = face
        return best_point, result_distance, best_face
