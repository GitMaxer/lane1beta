"""Finite actual-source candidate selection, prior residual diagnostic only.
No held outcome or guard enters proposal-set selection. A fitted candidate
must still independently qualify fit/cal and distinct old/new source guards.
"""
from dataclasses import dataclass
import itertools,random,math
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from .enrollment import actual_reconstruct,pin
from .packed import PackedLaw

@dataclass(frozen=True,slots=True)
class Item:
    source:str
    cell:tuple
    residual:float
@dataclass(frozen=True,slots=True)
class Pool:
    old:object
    observer_pin:object
    axis:int
    categories:tuple
    items:tuple

def actual_pool(old,members,*,axis,categories):
    require(type(old)is PackedLaw and old.current()and type(members)is tuple and 0<len(members)<=256 and tuple(sorted(set(members)))==members and not(set(members)&set(old.members)),'actual un-enrolled fit candidate roster')
    require(type(axis)is int and 0<=axis<len(old.selection.support)and type(categories)is tuple and categories and not(set(categories)&set(old.selection.support[axis])),'explicit novel typed scope')
    source=pin(old.observer);chains=actual_reconstruct(old.observer,members);fi=FEATURES.index(old.feature);xs=[];ys=[]
    for k in members:
        c=chains[k];require(c.part=='fit'and c.cell[axis]in categories and c.alphas[fi]is not None,'independent actually acquired fit candidate')
        xs.append(c.cell);ys.append(c.alphas[fi])
    # This numerical use of the old model outside its admitted support is
    # diagnostic only. Never return it as source or a learned hypothesis.
    p=old.spec.predict(np.array(xs));require(np.isfinite(p).all(),'finite diagnostic prior')
    items=tuple(Item(k,c,float(y-z))for k,c,y,z in zip(members,xs,ys,p,strict=True));require(old.current()and pin(old.observer)==source,'candidate source changed')
    return Pool(old,source,axis,categories,items)

def coverage(items,n):
    # Source cell metadata only. Maximize joint pair coverage for the
    # selected actual typed subset; deterministic canonical source ID ties.
    require(0<=n<=len(items),'finite selection budget')
    left=list(items);out=[];seen=set()
    feats=lambda z:set((i,j,z.cell[i],z.cell[j])for i,j in itertools.combinations(range(len(z.cell)),2))
    while len(out)<n:
        z=min(left,key=lambda v:(-len(feats(v)-seen),v.source));left.remove(z);out.append(z);seen|=feats(z)
    return tuple(sorted(x.source for x in out))

def propose(pool,budget,policy,*,seed=0,tolerance=.012):
    require(type(pool)is Pool and pool.old.current()and pin(pool.old.observer)==pool.observer_pin and type(budget)is int and 1<=budget<=len(pool.items),'current actual source candidate metadata and bounded budget')
    require(policy in ('uniform','structural','high_residual','consensus','all'),'explicit fixed selector')
    z=pool.items
    if policy=='all':require(budget==len(z),'whole pool different explicit budget');return tuple(sorted(x.source for x in z)),dict(status='candidate',count=len(z))
    if policy=='uniform':return tuple(sorted(x.source for x in random.Random(seed).sample(list(z),budget))),dict(status='candidate',count=budget)
    if policy=='structural':return coverage(z,budget),dict(status='candidate',count=budget)
    if policy=='high_residual':return tuple(sorted(x.source for x in sorted(z,key=lambda x:(-abs(x.residual),x.source))[:budget])),dict(status='candidate',count=budget)
    require(tolerance==.012,'frozen independent diagnostic tolerance')
    # Exact finite residual-window enumeration on already-observed fit
    # candidates. No held/cal/guard evidence used, no inferred source value.
    ordered=sorted(z,key=lambda x:(x.residual,x.source));windows=[]
    for i,a in enumerate(ordered):
        k=i
        while k<len(ordered) and ordered[k].residual-a.residual<=tolerance:k+=1
        windows.append(tuple(ordered[i:k]))
    best=max(windows,key=lambda xs:(len(xs),tuple(sorted(x.source for x in xs))))
    chosen=set(v.source for v in best)
    # Distinct competing regime, not neighboring overlapping windows of
    # the same cluster. Require a strict finite support margin; never average
    # or break a genuinely tied opposite regime by identity.
    other=max((len(xs)for xs in windows if not chosen.intersection(v.source for v in xs)),default=0)
    margin=max(2,math.ceil(.1*budget))
    if len(best)<budget or len(best)-other<margin:
        return (),dict(status='unresolved_fit_regimes',best=len(best),disjoint_rival=other,required=budget,margin=margin)
    return coverage(best,budget),dict(status='diagnostic_consensus_candidate',best=len(best),disjoint_rival=other,required=budget,margin=margin)
