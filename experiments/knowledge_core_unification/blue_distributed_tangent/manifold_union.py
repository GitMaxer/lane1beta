"""Bounded local-subspace discovery from unlabeled paired HKB observations.

FIT-only RANSAC candidate generation and fixed two-chart selection by an
explicit coefficient+model cost proxy. CAL qualifies selected charts once;
HELD never chooses rank, membership rules or thresholds. Actual new source
values, not identity or target labels, choose exact compression/fallback.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import numpy as np
from ..hkb.contract import encode,require
from .memory import free
from .manifold import Chart,evidence_panels,EPS,_issue_chart

@dataclass(frozen=True)
class UnionFit:
    charts:tuple
    receipts:tuple
    fit_cost:float
    baseline_cost:float
    candidates:int
    trials:int

def _subspace(x):
    mean=x.mean(0);_,s,v=np.linalg.svd(x-mean,full_matrices=False)
    rank=int(np.count_nonzero(s>EPS*max(1.,s[0])))
    return mean,v[:rank].T

def _errors(x,mean,a):
    d=x-mean
    return np.max(np.abs(d-d@a@a.T),axis=1)

def fit_union(calibration,location,predicate,*,seed=9901,max_charts=2,trials_per_rank=384):
    require(type(seed)is int and 0<=seed<2**32 and type(max_charts)is int and 1<=max_charts<=3
            and type(trials_per_rank)is int and 32<=trials_per_rank<=1024,"bounded discovery")
    location,epoch,fit,cal,groups,pins=evidence_panels(calibration,location,predicate)
    x=np.stack([free(f) for f in fit]);y=np.stack([free(f) for f in cal]);dim=x.shape[1];rng=np.random.default_rng(seed)
    # Candidate keyed by exact FIT inlier set. No ground-truth mode.
    pool={}
    def add(mean,a):
        rank=a.shape[1]
        if not 0<rank<dim:return
        members=_errors(x,mean,a)<=EPS
        if members.sum()<max(16,2*rank+4):return
        mean,a=_subspace(x[members]);rank=a.shape[1]
        if not 0<rank<dim:return
        members=_errors(x,mean,a)<=EPS
        if members.sum()<max(16,2*rank+4):return
        key=np.packbits(members).tobytes()
        pool[key]=(mean,a,members)
    add(*_subspace(x))
    trials=0
    for target in (4,8,12,16,24,32):
        if target>=dim or target+1>len(x):continue
        for _ in range(trials_per_rank):
            idx=rng.choice(len(x),target+1,replace=False);add(*_subspace(x[idx]));trials+=1
    # Keep only top 16 individual FIT savings; small bounded combinatorial
    # selection compares whole candidate sets before calibration.
    def individual(z):
        _,a,m=z;r=a.shape[1]
        return int(m.sum())*(dim-r)-dim*(r+1)
    # Deflation exposes a less frequent local manifold after a first chart.
    # This still uses FIT only; it does not inspect CAL/HELD residuals to
    # discover new modes. Bound the number of complement hypotheses.
    initial=sorted(pool.values(),key=individual,reverse=True)[:16]
    for _,_,members in initial:
        if np.count_nonzero(~members)>=16:add(*_subspace(x[~members]))
    candidates=sorted(pool.values(),key=individual,reverse=True)[:16]
    best=();bestcost=float(len(x)*dim)
    for k in range(1,min(max_charts,len(candidates))+1):
        for selected in combinations(candidates,k):
            counts=np.full(len(x),dim,dtype=float);cost=0
            for mean,a,members in selected:
                counts[members]=np.minimum(counts[members],a.shape[1])
                # Include chart coefficients plus a conservative metadata unit
                # penalty, not per-held identity labels.
                cost+=dim*(a.shape[1]+1)+16
            cost+=counts.sum()
            if cost<bestcost:bestcost=float(cost);best=selected
    # CAL only accepts/rejects selected charts, never re-ranks candidate sets.
    charts=[];receipts=[];left,right=calibration.roles[predicate]
    route=location+(predicate,left,right)
    binding=(calibration._owner,calibration._atlas,epoch)
    for mean,a,members in best:
        rank=a.shape[1];errors=_errors(y,mean,a);cal_in=errors<=EPS
        accepted=int(cal_in.sum())>=max(8,rank)
        fe=float(max(_errors(x[members],mean,a)));ce=float(max(errors[cal_in])) if cal_in.any() else 1e100
        proof=sha256(encode([calibration._owner.namespace,pins,"union-v1",seed,
                            np.flatnonzero(members).tolist()])).hexdigest()
        p=Chart(calibration,epoch,route,fit[0].mask,rank,mean.astype("<f8").tobytes(),a.astype("<f8").tobytes(),
                accepted,fe,ce,groups,proof,"",binding)
        chart=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,accepted,fe,ce,groups,proof,p.computed(),binding)
        receipts.append(dict(rank=rank,fit_support=int(members.sum()),cal_support=int(cal_in.sum()),
                             fit_error=fe,cal_error=ce,accepted=accepted))
        if accepted:charts.append(_issue_chart(chart))
    require(all(c.current() for c in charts) and calibration._atlas.epoch==epoch,"concurrent calibration")
    return UnionFit(tuple(charts),tuple(receipts),bestcost,float(len(x)*dim),len(pool),trials)
