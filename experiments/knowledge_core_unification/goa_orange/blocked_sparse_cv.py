"""FIT-only actor×activity blocked selection for sparse observed charts.

Every evaluation row is held out along BOTH participant and activity.
Training uses intersection of complements (exclude all rows of either
held axis). Scaling from that training fold only. Score each candidate
on the held intersection, pool all intersections exactly once, give
one mean-error vote per participant. Independent outer CAL/HELD remain
untouched. Same candidate subsets/rank/lambda budget as CSA21. This is
transfer-oriented model selection, not an unbiased nested estimate of
the selected model or proof of context generalization.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from itertools import combinations
import numpy as np
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES
from .reduced_rank_interspace import FRACTIONS,_fit_family_arrays
from .rank_selection_fast import _raw,_basis_guard
from .sparse_observed_map import SparseFitScore,SparseSelectionFamily

@dataclass(frozen=True)
class BlockedFold:
    held_actors:tuple
    held_activities:tuple
    train_indices:tuple[int,...]
    validation_indices:tuple[int,...]
    execution_permitted:bool=field(default=False,init=False)

def make_blocked_folds(groups,activities,*,seed=0,actor_folds=5,activity_folds=3):
    g,a=np.asarray(groups),np.asarray(activities)
    if g.ndim!=1 or a.shape!=g.shape or g.dtype.kind not in "iu" or type(actor_folds)is not int or type(activity_folds)is not int:
        raise ValueError("explicit actor/activity FIT labels")
    users=sorted(set(g));contexts=sorted(set(a))
    if not 2<=actor_folds<=len(users)or not 2<=activity_folds<=len(contexts):raise ValueError("bounded blocked axes")
    rng=np.random.default_rng(seed)
    U=tuple(tuple(map(int,z))for z in np.array_split(rng.permutation(users),actor_folds))
    A=tuple(tuple(map(str,z))for z in np.array_split(rng.permutation(contexts),activity_folds))
    # Canonicalize context labels to strings once for exact membership.
    a=np.asarray(a,dtype=str);out=[];seen=np.zeros(len(g),dtype=np.int64)
    for u in U:
        ia=np.isin(g,u)
        for act in A:
            ic=np.isin(a,act)
            train=np.flatnonzero(~ia&~ic);valid=np.flatnonzero(ia&ic)
            if not len(valid)or len(set(g[train]))<3 or len(set(a[train]))<2:
                raise ValueError("empty or unsupported blocked fold")
            if set(g[train])&set(g[valid])or set(a[train])&set(a[valid]):raise AssertionError("blocked-axis leakage")
            seen[valid]+=1
            out.append(BlockedFold(u,act,tuple(map(int,train)),tuple(map(int,valid))))
    if not np.all(seen==1):raise AssertionError("exact one held intersection per FIT row")
    return tuple(out)

@dataclass(frozen=True)
class BlockedSparseFamily:
    family:SparseSelectionFamily
    folds:tuple[BlockedFold,...]
    evaluated_rows:int
    excluded_axis_rows:int
    min_training_groups:int
    min_training_activities:int
    candidate_count:int
    execution_permitted:bool=field(default=False,init=False)

def fit_blocked_sparse_family(X,Y,g,activities,blocks,*,sizes=(1,2,3),ranks=(1,2,3,4,6),
                              seed=0,actor_folds=5,activity_folds=3):
    X,Y,g,a=np.asarray(X,float),np.asarray(Y,float),np.asarray(g),np.asarray(activities,dtype=str)
    unique=sorted(set(g))
    if (X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y)or g.shape!=(len(X),)or a.shape!=(len(X),)
        or g.dtype.kind not in "iu" or len(unique)<5 or not np.isfinite(X).all()or not np.isfinite(Y).all()
        or type(blocks)is not tuple or not 1<=len(blocks)<=8 or
        tuple(sorted(i for b in blocks for i in b))!=tuple(range(X.shape[1]))or
        any(type(b)is not tuple or not b or tuple(sorted(set(b)))!=b for b in blocks)
        or type(sizes)is not tuple or any(type(s)is not int or not 1<=s<=len(blocks)for s in sizes)
        or type(ranks)is not tuple or not ranks or len(set(ranks))!=len(ranks)or any(type(r)is not int or r<1 for r in ranks)):
        raise ValueError("finite explicit blocked FIT source")
    folds=make_blocked_folds(g,a,seed=seed,actor_folds=actor_folds,activity_folds=activity_folds)
    min_groups=min(len(set(g[list(f.train_indices)]))for f in folds)
    min_act=min(len(set(a[list(f.train_indices)]))for f in folds)
    sizes=tuple(sorted(set((*sizes,len(blocks)))))
    subsets={ids:tuple(sorted(i for b in ids for i in blocks[b]))
             for n in sizes for ids in combinations(range(len(blocks)),n)}
    rank_grid={ids:tuple(r for r in ranks if r<=min(len(idx),Y.shape[1],len(unique)-2))for ids,idx in subsets.items()}
    # Preserve the old exact candidate grid. If a blocked fold cannot
    # support it with independent actors, refuse rather than silently
    # remove a candidate or use repeated activity rows as new actors.
    if any(r+2>min_groups for rr in rank_grid.values()for r in rr):
        raise ValueError("blocked fold independent rank capacity below original grid")
    # Row-level held-intersection losses accumulated into one mean vote
    # per original FIT participant. Different activity folds remain
    # repeated observations of that same actor, not more evidence votes.
    _,gi,count=np.unique(g,return_inverse=True,return_counts=True)
    loss_sums={(ids,r,float(f)):np.zeros(len(unique))for ids,rr in rank_grid.items()for r in rr for f in FRACTIONS}
    full_sums={f:np.zeros(len(unique))for f in CHOICES}
    total_eval=excluded=0
    for fold in folds:
        ti=np.asarray(fold.train_indices);vi=np.asarray(fold.validation_indices)
        total_eval+=len(vi);excluded+=len(X)-len(ti)-len(vi)
        w=weights(g[ti]);xm,xs=moments(X[ti],w);ym,ys=moments(Y[ti],w)
        x=(X[ti]-xm)/xs;y=(Y[ti]-ym)/ys;vx=(X[vi]-xm)/xs;vy=(Y[vi]-ym)/ys
        for ids,idx in subsets.items():
            rr=rank_grid[ids]
            if not rr:continue
            columns=list(idx);maps=_fit_family_arrays(x[:,columns],y,g[ti],rr,FRACTIONS,"ridge",_raw,_basis_guard)
            for (r,f),(P,Q,t)in maps.items():
                err=np.mean(((vx[:,columns]@P)@Q+t-vy)**2,axis=1)
                np.add.at(loss_sums[ids,r,float(f)],gi[vi],err)
        for f in CHOICES:
            M,t=fit_ridge(x,y,g[ti],f);err=np.mean((vx@M+t-vy)**2,axis=1)
            np.add.at(full_sums[f],gi[vi],err)
    assert total_eval==len(X)
    losses={k:v/count for k,v in loss_sums.items()};full={k:v/count for k,v in full_sums.items()}
    scores={}
    for ids,rr in rank_grid.items():
        for r in rr:
            f=min(FRACTIONS,key=lambda f:float(np.mean(losses[ids,r,float(f)])))
            z=losses[ids,r,float(f)]
            scores[ids,r]=SparseFitScore(ids,subsets[ids],r,float(f),float(np.mean(z)),
                                       float(z.std(ddof=1)/np.sqrt(len(z))),tuple(map(float,z)))
    # Exact same final all-FIT arithmetic and simple control ordering as
    # existing sparse family; only candidate validation split changed.
    w=weights(g);xm,xs=moments(X,w);ym,ys=moments(Y,w);x=(X-xm)/xs;y=(Y-ym)/ys
    f=min(CHOICES,key=lambda f:float(np.mean(full[f])));M,t=fit_ridge(x,y,g,f)
    var=w@((X-xm)**2);cross=(x*np.sqrt(w)[:,None]).T@(y*np.sqrt(w)[:,None])
    vorder=tuple(sorted(range(len(blocks)),key=lambda i:(-float(np.sum(var[list(blocks[i])])),i)))
    corder=tuple(sorted(range(len(blocks)),key=lambda i:(-float(np.linalg.norm(cross[list(blocks[i])])),i)))
    fam=SparseSelectionFamily(X,Y,g,blocks,scores,xm,xs,ym,ys,M,t,float(f),vorder,corder)
    return BlockedSparseFamily(fam,folds,total_eval,excluded,min_groups,min_act,len(scores))
