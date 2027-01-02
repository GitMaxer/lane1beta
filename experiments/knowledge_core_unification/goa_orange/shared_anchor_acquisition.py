"""FIT source-only stratified common-anchor acquisition.

Select exact observed anchor IDs with bounded per-stratum quota. No
target values, graph discovery, missing source fabrication, or held
labels enter the selection policy.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_wisdm_interspace import weights,moments

@dataclass(frozen=True)
class AnchorPlan:
    strategy:str
    selected:tuple[str,...]
    strata:tuple
    quota:int
    source_rows:int
    source_bytes:int
    coverage_rms:float
    logdet:float
    condition:float
    selection_sha:str
    elapsed_ms:float
    execution_permitted:bool=field(default=False,init=False)

def select_shared_anchors(X,ids,groups,contexts,ordinals,*,quota=1,strategy='medoid',seed=0,eligible=None,strata_limit=None):
    """Fixed quota per explicit (actual group, FIT context) stratum.

    Source-only exact ID inventory; optional eligible subset may omit
    previously acquired anchors. A deterministic stratum cap allocates
    over groups in round-robin order. No hidden target access.
    """
    t=perf_counter();X=np.asarray(X,dtype=float);ids=tuple(ids);groups=tuple(groups);contexts=tuple(contexts);ordinals=tuple(ordinals);n=len(ids)
    if (X.ndim!=2 or len(X)!=n or not 1<=X.shape[1]<=128 or not np.isfinite(X).all()or n<1 or len(set(ids))!=n
        or any(type(k)is not str or not k for k in ids)or len(groups)!=n or len(contexts)!=n or len(ordinals)!=n
        or any(type(g)is not int for g in groups)or any(type(c)is not int for c in contexts)or any(type(o)is not int or o<0 for o in ordinals)
        or type(quota)is not int or quota<1 or type(seed)is not int or strategy not in ('first','last','uniform','balanced','medoid','dopt','maxmin')):
        raise ValueError('explicit bounded FIT source candidate inventory')
    if eligible is None:eligible=set(ids)
    else:
        eligible=set(eligible)
        if not eligible<=set(ids):raise ValueError('unknown source anchor eligibility')
    strata={}
    for i,k in enumerate(ids):
        if k in eligible:strata.setdefault((groups[i],contexts[i]),[]).append(i)
    strata={k:v for k,v in strata.items()if len(v)>=quota}
    if not strata:raise ValueError('no source strata meeting explicit quota')
    def tie(i,salt=0):return sha256(repr((seed,salt,ids[i])).encode()).hexdigest()
    if strata_limit is not None:
        if type(strata_limit)is not int or not 1<=strata_limit<=len(strata):raise ValueError('explicit budget cap on eligible strata')
        by={}
        for g,c in strata:by.setdefault(g,[]).append((g,c))
        for g in by:by[g].sort(key=lambda s:sha256(repr((seed,s)).encode()).hexdigest())
        chosen=[]
        for i in range(max(map(len,by.values()))):
            for g in sorted(by):
                if i<len(by[g])and len(chosen)<strata_limit:chosen.append(by[g][i])
        strata={s:strata[s]for s in chosen}
    # Normalization uses all supplied FIT source candidates, same for all
    # acquisition strategies. All these candidate reads are charged.
    mu,scale=moments(X,weights(np.asarray(groups)));Z=(X-mu)/scale;d=Z.shape[1];selected=[]
    if strategy in ('first','last','uniform','balanced','medoid'):
        for (g,c),ix in sorted(strata.items()):
            ordered=sorted(ix,key=lambda i:(ordinals[i],ids[i]))
            if strategy=='first':chosen=ordered[:quota]
            elif strategy=='last':chosen=ordered[-quota:]
            elif strategy=='uniform':chosen=sorted(ix,key=tie)[:quota]
            elif strategy=='balanced':
                offset=int(sha256(repr((seed,g,c)).encode()).hexdigest()[:16],16)%len(ix)
                chosen=[ordered[(offset+j)%len(ordered)]for j in range(quota)]
            else:
                # For quota>1 exact small within-stratum k-medoids objective
                # (one or two acquisitions in our protocol). No target used.
                from itertools import combinations
                if len(ix)>24:raise ValueError('medoid candidate bound')
                if quota>3:raise ValueError('medoid quota bound')
                choices=list(combinations(ix,quota));chosen=min(choices,key=lambda p:(float(np.mean(np.min(np.sum((Z[ix,None,:]-Z[np.asarray(p)][None,:,:])**2,axis=2),axis=1))),tuple(tie(i)for i in p)))
            selected.extend(chosen)
    else:
        counts={k:0 for k in strata};owner={i:k for k,v in strata.items()for i in v};available=set(owner);G=np.eye(d+1);V=np.column_stack((Z,np.ones(n)))
        while any(v<quota for v in counts.values()):
            cand=tuple(i for i in available if counts[owner[i]]<quota)
            if not cand:raise ArithmeticError('quota exhausted')
            if strategy=='dopt':
                inv=np.linalg.inv(G);score=np.einsum('ij,jk,ik->i',V[list(cand)],inv,V[list(cand)])
            elif selected:
                score=np.min(np.sum((Z[list(cand),None,:]-Z[np.asarray(selected)][None,:,:])**2,axis=2),axis=1)
            else:score=np.sum(Z[list(cand)]**2,axis=1)
            best=max(zip(cand,score,strict=True),key=lambda p:(float(p[1]),tie(p[0])))[0]
            selected.append(best);counts[owner[best]]+=1;available.remove(best);G+=np.outer(V[best],V[best])
    chosen=tuple(sorted(ids[i]for i in selected));S=set(selected)
    # Representativeness diagnostic: only declared selected strata, all
    # original source candidates in those strata including exclusions.
    original={}
    for i in range(n):
        k=groups[i],contexts[i]
        if k in strata:original.setdefault(k,[]).append(i)
    losses=[]
    for k,ix in original.items():
        jj=[i for i in strata[k]if i in S]
        losses.append(float(np.mean(np.min(np.sum((Z[ix,None,:]-Z[np.asarray(jj)][None,:,:])**2,axis=2),axis=1))))
    V=np.column_stack((Z[selected],np.ones(len(selected))));gram=np.eye(d+1)+V.T@V
    digest=sha256(repr((strategy,seed,quota,chosen,tuple(sorted(strata)),tuple(sorted(eligible)),strata_limit)).encode()+np.asarray(X,dtype='<f8').tobytes()+repr((ids,groups,contexts,ordinals)).encode()).hexdigest()
    return AnchorPlan(strategy,chosen,tuple(sorted(strata)),quota,n,X.nbytes,float(np.sqrt(np.mean(losses))),float(np.linalg.slogdet(gram)[1]),float(np.linalg.cond(gram)),digest,(perf_counter()-t)*1000)
