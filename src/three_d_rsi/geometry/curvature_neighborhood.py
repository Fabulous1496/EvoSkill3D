"""Exact sphere/edge query using midpoint trees stratified by edge length.

Avoid one long scene edge inflating the query radius of all short edges.
Does not alter geometry, graph, intersection predicate, or neighborhood sets.
"""
import numpy as np
from scipy.spatial import cKDTree
from three_d_rsi.geometry.detail_metrics import segment_distance

class BinnedNeighborhood:
    def __init__(self,vertices,faces,diagonal,minimum_radius,angle=30.,weld_relative=1e-8):
        from three_d_rsi.geometry.curvature import smooth_face_labels
        _,self.face_unique,self.pairs,self.segments=smooth_face_labels(vertices,faces,diagonal,angle,weld_relative,return_adjacency=True)
        self.groups=[]
        if not len(self.segments):return
        delta=self.segments[:,1]-self.segments[:,0];length=np.linalg.norm(delta,axis=1)
        exponent=np.frexp(length)[1]
        for label in np.unique(exponent):
            owners=np.flatnonzero(exponent==label)
            centers=self.segments[owners,0]+delta[owners]*.5
            self.groups.append((cKDTree(centers),owners,float(length[owners].max()/2)))

    def faces_for(self,center,radius,center_face):
        if center_face<0:return np.empty(0,int)
        parts=[owners[tree.query_ball_point(center,(radius+cover)*(1+1e-12))] for tree,owners,cover in self.groups]
        candidates=np.concatenate(parts) if parts else np.empty(0,int)
        if not len(candidates):return np.array([center_face],int)
        candidates=candidates[segment_distance(center[None,:],self.segments[candidates])<=radius]
        graph={}
        for left,right in self.pairs[candidates]:
            graph.setdefault(int(left),[]).append(int(right));graph.setdefault(int(right),[]).append(int(left))
        reached={int(center_face)};queue=[int(center_face)]
        while queue:
            for other in graph.get(queue.pop(),[]):
                if other not in reached:reached.add(other);queue.append(other)
        return np.array(sorted(reached),int)
