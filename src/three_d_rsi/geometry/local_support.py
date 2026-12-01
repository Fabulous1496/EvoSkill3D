"""Bounded uniform support on the connected mesh sheet inside an anchor ball.

Clip triangles to the ball's bounding cube before area sampling, then reject
outside the sphere. No surface extrapolation, threshold changes or new GT anchors.
"""
import numpy as np
from three_d_rsi.geometry.surface_sampling import sample


def clip_triangle(triangle, center, radius):
    polygon=list((triangle-center)/radius)
    for axis in range(3):
        for sign in (-1,1):
            if not polygon:return []
            result=[]
            for a,b in zip(polygon,polygon[1:]+polygon[:1]):
                da=1-sign*a[axis];db=1-sign*b[axis]
                if da>=0:result.append(a)
                if (da>=0)!=(db>=0):result.append(a+(b-a)*(da/(da-db)))
            polygon=result
    return [np.asarray([polygon[0],polygon[j],polygon[j+1]]) for j in range(1,len(polygon)-1)]


class LocalSupport:
    def __init__(self,vertices,faces,labels,face_normals,seed,samples=256,max_faces=4096):
        self.triangles=vertices[faces];self.normals=face_normals;self.labels=labels
        self.seed=seed;self.samples=samples;self.max_faces=max_faces
        self.order=np.argsort(labels,kind='stable');self.sorted_labels=labels[self.order]
        self.attempts=0;self.added=0;self.face_budget_skips=0

    def __call__(self,center,radius,reachable,anchor,scale):
        self.attempts+=1
        left=np.searchsorted(self.sorted_labels,reachable,'left');right=np.searchsorted(self.sorted_labels,reachable,'right')
        if int(np.sum(right-left))>self.max_faces:
            self.face_budget_skips+=1
            return np.empty((0,3)),np.empty((0,3))
        owners=np.concatenate([self.order[l:r] for l,r in zip(left,right)]) if len(left) else np.empty(0,int)
        # Duplicate faces were welded by the same neighborhood operator.
        if len(owners):owners=owners[np.unique(self.labels[owners],return_index=True)[1]]
        pieces=[];normals=[]
        for owner in owners:
            for tri in clip_triangle(self.triangles[owner],center,radius):
                if np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))>1e-20:
                    pieces.append(tri);normals.append(self.normals[owner])
        if not pieces:return np.empty((0,3)),np.empty((0,3))
        v=np.asarray(pieces).reshape(-1,3);f=np.arange(len(v)).reshape(-1,3)
        points,faces=sample(v,f,self.samples,self.seed+104729*anchor+1009*scale)
        keep=np.sum(points*points,axis=1)<=1
        self.added+=int(keep.sum())
        return center+radius*points[keep],np.asarray(normals)[faces[keep]]
