"""Unsupervised bounded context-anchor discovery from raw sensor readings.
No supplied context labels or count. Ambiguous chained components and unstable
repeat-half clusters are withheld; inference uses explicit distance margins.
"""
from dataclasses import dataclass
import math,collections
import numpy as np
RADIUS=.36;MAX_DIAMETER=.84;MIN_HALF=4;CENTER_MATCH=.22;MARGIN=.25;INFERENCE_RADIUS=1.30;TRAIN_RADIUS=.45
MAX_ANCHORS=256;MAX_DIMS=16
@dataclass(frozen=True)
class Cluster:
    uid:str
    center:tuple[float,...]
    support:int
@dataclass(frozen=True)
class Discovery:
    clusters:tuple[Cluster,...]
    anchor_count:int
    admitted_anchor_count:int
    excluded_anchor_count:int
    complete_support:bool

def require(ok,msg):
    if not ok:raise ValueError(msg)

def array(x):
    v=np.asarray(x,dtype=float);require(v.ndim==1 and 1<=len(v)<=MAX_DIMS and np.isfinite(v).all()and np.abs(v).max()<=1e5,'bounded finite context sensory read');return v

def cluster_once(xs,min_count):
    n=len(xs);d=np.linalg.norm(xs[:,None,:]-xs[None,:,:],axis=2);graph=[set(np.flatnonzero(d[i]<=RADIUS).tolist())-{i}for i in range(n)];seen=set();out=[]
    for i in range(n):
        if i in seen:continue
        component={i};todo=[i];seen.add(i)
        while todo:
            j=todo.pop()
            for k in graph[j]-seen:component.add(k);seen.add(k);todo.append(k)
        ix=tuple(sorted(component));diam=float(d[np.ix_(ix,ix)].max())
        if len(ix)>=min_count and diam<=MAX_DIAMETER:out.append((tuple(xs[list(ix)].mean(0)),ix))
    return out

def discover(observations):
    require(type(observations)is tuple and 8<=len(observations)<=MAX_ANCHORS and len(observations)%2==0,'bounded paired repeat context anchors')
    xs=np.stack([array(v)for v in observations]);full=cluster_once(xs,2*MIN_HALF);halves=[cluster_once(xs[i::2],MIN_HALF)for i in (0,1)]
    valid=[]
    for center,ix in full:
        matched=[]
        for h in halves:
            candidates=[(v,q)for v,q in h if float(np.linalg.norm(np.asarray(v)-center))<=CENTER_MATCH]
            matched.append(len(candidates)==1)
        if all(matched):valid.append((center,ix))
    valid.sort(key=lambda p:p[0]);clusters=tuple(Cluster(f'inferred-context-{i}',tuple(float(v)for v in center),len(ix))for i,(center,ix)in enumerate(valid));admitted=sum(c.support for c in clusters)
    return Discovery(clusters,len(xs),admitted,len(xs)-admitted,admitted==len(xs))

def training_assign(d,v):
    if not d.clusters:return None
    x=array(v);dist=sorted((float(np.linalg.norm(x-c.center)),c.uid)for c in d.clusters)
    if dist[0][0]>TRAIN_RADIUS or (len(dist)>1 and dist[1][0]-dist[0][0]<MARGIN):return None
    return dist[0][1]

def sensory_candidates(d,v):
    ids=frozenset(c.uid for c in d.clusters)
    if v is None:return ids,'missing_sensor',False
    x=array(v);dist=sorted((float(np.linalg.norm(x-c.center)),c.uid)for c in d.clusters)
    if not dist or dist[0][0]>INFERENCE_RADIUS:return frozenset(),'sensor_out_of_support',False
    best=dist[0][0];cand=frozenset(uid for z,uid in dist if z<=best+MARGIN and z<=INFERENCE_RADIUS)
    return cand,'reliable_sensor'if len(cand)==1 else 'ambiguous_sensor',len(cand)==1
