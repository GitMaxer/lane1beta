"""Bounded fixed-decoder subset qualification, not evidence of physical synapse causality.
Masks whole two-port order relations to zero (absence), no refit during search.
Validation only; held-out data never enter select_anchors. All hypotheses are virtual.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


def _ids(ids, n):
    ids=tuple(ids)
    if any(type(i) is not int or not 0<=i<n for i in ids) or tuple(sorted(set(ids)))!=ids:
        raise ValueError('sorted unique pair ids required')
    return ids


def mask_pairs(x, base_width, keep):
    a=np.asarray(x)
    if a.ndim!=2 or len(a)==0 or type(base_width) is not int or not 0<=base_width<=a.shape[1] or (a.shape[1]-base_width)%2 or not np.isfinite(a).all():
        raise ValueError('invalid feature matrix')
    n=(a.shape[1]-base_width)//2; keep=_ids(keep,n)
    if not np.isin(a[:,base_width:], [0,1]).all() or np.any(a[:,base_width:].reshape(len(a),n,2).sum(2)>1):
        raise ValueError('invalid binary relation states')
    out=a.copy()
    for i in set(range(n))-set(keep):out[:,base_width+2*i:base_width+2*i+2]=0
    return out


def losses(logits,y):
    p=np.asarray(logits,dtype=float); y=np.asarray(y)
    if p.ndim!=2 or p.shape[1]<2 or not len(p) or not np.isfinite(p).all() or y.shape!=(len(p),) or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=p.shape[1])):raise ValueError('invalid logits/outcomes')
    z=p-p.max(1,keepdims=True)
    return np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y],p.argmax(1)==y


@dataclass(frozen=True)
class AnchorSelection:
    keep: tuple
    single_delta: tuple
    validation_delta: float
    evaluated: int
    full_correct: int
    kept_correct: int
    exhausted: bool


def select_anchors(x,y,base_width,predict,*,max_evaluations=64,tolerance=.01):
    """Exhaustive when budget permits; otherwise conservative partial search.
    Count full baseline and every ablation. No individual correct validation answer
    may become wrong; mean NLL increase at most tolerance, relative to full graph.
    If insufficient budget to complete singles, reject config rather than imply scores.
    """
    a=np.asarray(x);mask_pairs(a,base_width,())
    n=(a.shape[1]-base_width)//2
    if n>12 or type(max_evaluations) is not int or not 1+n<=max_evaluations<=4096 or not np.isfinite(tolerance) or tolerance<0:raise ValueError('invalid search budget')
    full=tuple(range(n));bl,bc=losses(predict(a.copy()),y);cache={full:(0.,int(bc.sum()),True)}
    def evaluate(ids):
        if ids not in cache:
            if len(cache)>=max_evaluations:return None
            l,c=losses(predict(mask_pairs(a,base_width,ids)),y)
            delta=float((l-bl).mean());cache[ids]=(delta,int(c.sum()),delta<=tolerance and not np.any(bc&~c))
        return cache[ids]
    singles=tuple(evaluate(tuple(j for j in full if j!=i))[0] for i in full)
    for k in range(n):
        for ids in combinations(full,k):
            if evaluate(ids) is None:break
        else:continue
        break
    keep=min((ids for ids,v in cache.items() if v[2]),key=lambda ids:(len(ids),cache[ids][0],ids))
    return AnchorSelection(keep,singles,cache[keep][0],len(cache),int(bc.sum()),cache[keep][1],len(cache)==2**n)


def deformation(before,after):
    """Relative Frobenius change of Jaccard distances, zero/zero distance 0."""
    a,b=np.asarray(before),np.asarray(after)
    if a.shape!=b.shape or a.ndim!=2 or not len(a) or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():raise ValueError('paired binary matrices required')
    def d(x):
        x=x.astype(float);i=x@x.T;u=x.sum(1)[:,None]+x.sum(1)[None,:]-i
        return np.divide(u-i,u,out=np.zeros_like(u),where=u>0)
    x=d(a);return float(np.linalg.norm(d(b)-x)/(np.linalg.norm(x)+1e-12))


def compact_order_stream(events,release,ticks,graph,keep,*,horizon=96,threshold=.18):
    """Run only retained pairs in a fresh frozen OrderBank; preserve original port
    identities at the interface by zero padding. No writes to scout or host.
    Returns full-width output and exact number of pair-loop visits.
    """
    from .relational_order import OrderBank
    s=np.asarray(events);r=np.asarray(release);t=np.asarray(ticks);g=tuple(graph);keep=_ids(keep,len(g))
    if s.ndim!=2 or not len(s) or s.shape[1]<2 or r.shape!=s.shape or t.shape!=(len(s),) or t.dtype.kind not in 'iu' or any(len(p)!=2 or not 0<=p[0]<p[1]<s.shape[1] for p in g) or len(set(g))!=len(g):raise ValueError('invalid frozen stream')
    m=OrderBank(s.shape[1],start_tick=int(t[0]),horizon=horizon,budget=max(1,len(keep)),threshold=threshold)
    m.graph=tuple(g[i] for i in keep);m.count=None
    a=np.zeros((len(s),2*len(g)),np.uint8)
    for k,(ti,x,q) in enumerate(zip(t,s,r)):
        v=m.step(int(ti),x,q)
        for j,i in enumerate(keep):a[k,2*i:2*i+2]=v[2*j:2*j+2]
    return a,len(s)*len(keep)
