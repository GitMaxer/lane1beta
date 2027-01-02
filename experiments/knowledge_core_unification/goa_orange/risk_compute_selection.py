"""FIT-only risk versus numeric map cost; independent CAL is a later gate.

This is model-selection research, not a causal utility claim. Outer whole
FIT-group folds estimate the decision algorithm; inner FIT-only
cross-validation chooses lambda/rank. For WISDM, fold scaling sees no
outer-held participant. Final map chosen before any CAL or HELD. No
fallback model may be tried after CAL refusal. Partial maps still leave
target complement unknown; numerical approximate outputs are diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from time import perf_counter

import numpy as np

from .benchmark_hapt_cross_space import angles
from .benchmark_wisdm_interspace import weights,moments,grouped_select,row_error
from .rank_selection_fast import select_rank_family_fast
from .reduced_rank_interspace import RankMap


MODELS=("mean","rank_small","rank_best","full")
POLICIES=("risk_best_full","cost_full","cost_compact")


@dataclass(frozen=True)
class DenseCandidate:
    matrix:np.ndarray
    origin:np.ndarray
    execution_permitted:bool=field(default=False,init=False)

    def predict(self,x):return x@self.matrix+self.origin
    @property
    def map_bytes(self):return self.matrix.nbytes+self.origin.nbytes


@dataclass(frozen=True)
class MeanCandidate:
    origin:np.ndarray
    execution_permitted:bool=field(default=False,init=False)

    def predict(self,x):return np.broadcast_to(self.origin,(len(x),len(self.origin)))
    @property
    def map_bytes(self):return self.origin.nbytes


@dataclass(frozen=True)
class FitFamily:
    models:dict
    task:str
    source_mean:np.ndarray
    source_scale:np.ndarray
    target_mean:np.ndarray
    target_scale:np.ndarray
    full_budget:int
    compact_budget:int
    small_rank_limit:int
    fit_group_ids:tuple
    fit_ms:float
    execution_permitted:bool=field(default=False,init=False)

    def errors(self,name,x,y):
        x=(np.asarray(x,dtype=float)-self.source_mean)/self.source_scale
        y=(np.asarray(y,dtype=float)-self.target_mean)/self.target_scale
        p=self.models[name].predict(x)
        return angles(p,y)if self.task=="hapt"else row_error(p,y)

    @property
    def scale_bytes(self):
        return 0 if self.task=="hapt"else sum(a.nbytes for a in
            (self.source_mean,self.source_scale,self.target_mean,self.target_scale))


def fit_family(X,Y,g,*,task,compact_rank,scaling=None,scaling_groups=(),models_requested=MODELS):
    """Complete FIT-only family. Shared normalization, same input groups."""
    t0=perf_counter()
    x,y=np.asarray(X,dtype=float),np.asarray(Y,dtype=float)
    g=np.asarray(g)
    if (task not in ("hapt","wisdm")or x.ndim!=2 or y.ndim!=2 or len(x)!=len(y)
        or g.shape!=(len(x),)or len(set(g))<3 or not np.isfinite(x).all()
        or not np.isfinite(y).all()):
        raise ValueError("finite grouped FIT inputs")
    ds,dt=x.shape[1],y.shape[1]
    full_bytes=8*(ds*dt+dt)
    max_rank=min(ds,dt,(ds*dt)//(ds+dt))
    if type(compact_rank)is not int or not 1<=compact_rank<=max_rank:
        raise ValueError("compact rank within full-map memory")
    # Same FIT observations/scaling for mean, reduced-rank and full ridge.
    w=weights(g)
    if task=="wisdm":
        if scaling is None:
            xm,xs=moments(x,w);ym,ys=moments(y,w)
        else:
            xm,xs,ym,ys=scaling
    else:
        xm=np.zeros(ds);xs=np.ones(ds);ym=np.zeros(dt);ys=np.ones(dt)
    X=(x-xm)/xs;Y=(y-ym)/ys
    if not models_requested or not set(models_requested)<=set(MODELS):
        raise ValueError("known FIT model names")
    models={}
    if "mean" in models_requested: models["mean"]=MeanCandidate(w@Y)
    if "full" in models_requested:
        M,t,_=grouped_select(X,Y,g)
        models["full"]=DenseCandidate(M,t)
    if set(models_requested)&{"rank_small","rank_best"}:
        grid=tuple(k for k in (1,2,3,4,6,8,12,16)if k<=max_rank)
        if max_rank not in grid:grid=tuple(sorted((*grid,max_rank)))
        if compact_rank not in grid:grid=tuple(sorted((*grid,compact_rank)))
        # Exact final map construction and strict candidate mechanism. Fast
        # private CV scoring proven in CSA09; near-tie falls back strict.
        reduced=select_rank_family_fast(X,Y,g,ranks=grid).selection
        scores={r[0]:r[2]for r in reduced.fit_group_scores}
        small=min((m for m in reduced.per_rank if m.requested_rank<=compact_rank),
                  key=lambda m:(scores[m.requested_rank],m.requested_rank))
        if "rank_small" in models_requested: models["rank_small"]=small
        if "rank_best" in models_requested: models["rank_best"]=reduced.best_rank
    return FitFamily(models,task,xm,xs,ym,ys,full_bytes,
                     8*((ds+dt)*compact_rank+dt),compact_rank,
                     tuple(sorted(set(g)|set(scaling_groups))),1000*(perf_counter()-t0))


def numeric_cost(m):
    """Persistent numeric bytes and multiply-add count per mapped vector."""
    if isinstance(m,MeanCandidate):
        return m.map_bytes,0,0
    if isinstance(m,RankMap):
        return m.map_bytes,m.P.size+m.Q.size,m.unknown_target_rank
    return m.map_bytes,m.matrix.size,0


@dataclass(frozen=True)
class NestedFit:
    final:FitFamily
    group_ids:tuple
    outer_errors:dict
    fit_ms:float
    outer_training_fits:int
    execution_permitted:bool=field(default=False,init=False)


def fit_outer(X,Y,groups,*,task,compact_rank,scale_reference=None,models_requested=MODELS):
    """Nested group CV: outer validation group absent from scaling, rank and λ selection."""
    t0=perf_counter()
    x,y,g=np.asarray(X,dtype=float),np.asarray(Y,dtype=float),np.asarray(groups)
    unique=sorted(set(g))
    if len(unique)<5:
        raise ValueError("five independent FIT groups for nested selection")
    errors={name:[]for name in models_requested}
    if scale_reference is not None:
        rx,ry,rg=(np.asarray(v)for v in scale_reference)
        if task!="wisdm" or not set(g)<=set(rg) or rx.shape[1]!=x.shape[1]or ry.shape[1]!=y.shape[1]:
            raise ValueError("FIT-only shared scale reference")
        def scaling(group=None):
            keep=np.ones(len(rg),bool)if group is None else rg!=group
            w=weights(rg[keep]);xm,xs=moments(rx[keep],w);ym,ys=moments(ry[keep],w)
            return xm,xs,ym,ys
    else:
        def scaling(group=None):return None
    scale_groups=lambda group=None:() if scale_reference is None else tuple(
        sorted(set(rg if group is None else rg[rg!=group])))
    for group in unique:
        keep=g!=group
        f=fit_family(x[keep],y[keep],g[keep],task=task,compact_rank=compact_rank,
                     scaling=scaling(group),scaling_groups=scale_groups(group),models_requested=models_requested)
        for name in models_requested:
            errors[name].append(tuple(map(float,f.errors(name,x[~keep],y[~keep]))))
    final=fit_family(x,y,g,task=task,compact_rank=compact_rank,scaling=scaling(),
                     scaling_groups=scale_groups(),models_requested=models_requested)
    return NestedFit(final,tuple(int(u)for u in unique),{k:tuple(v)for k,v in errors.items()},
                     1000*(perf_counter()-t0),len(unique))


@dataclass(frozen=True)
class FitRisk:
    model:str
    fail_rate:float
    loss:float
    loss_se:float
    map_bytes:int
    multiply_adds:int
    unknown_target_rank:int


def risk_table(nested,tolerance):
    if not isinstance(tolerance,(int,float))or not np.isfinite(tolerance)or tolerance<=0:
        raise ValueError("positive predeclared tolerance")
    out={}
    for name in nested.outer_errors:
        e=nested.outer_errors[name]
        # One vote per independent outer FIT group, never one vote per
        # repeated activity window. Bounded normalized squared loss =
        # risk preference, not a probabilistic confidence interval.
        fail=np.asarray([np.mean(np.asarray(row)>tolerance)for row in e])
        loss=np.asarray([np.mean(np.minimum((np.asarray(row)/tolerance)**2,4.))for row in e])
        mem,ops,unk=numeric_cost(nested.final.models[name])
        out[name]=FitRisk(name,float(fail.mean()),float(loss.mean()),
                          float(loss.std(ddof=1)/np.sqrt(len(loss))),mem,ops,unk)
    return out


@dataclass(frozen=True)
class FitDecision:
    status:str
    model:str|None
    policy:str
    eligible:tuple[str,...]
    fit_risk:FitRisk|None
    memory_budget:int
    max_fit_failure:float
    execution_permitted:bool=field(default=False,init=False)


def decide(nested,tolerance,policy,*,max_fit_failure=.20):
    """Select exactly one FIT model or abstain before independent CAL.

    The empirical outer group failure budget and compact one-SE heuristic
    are predeclared preferences, not confidence guarantees.
    """
    if policy not in POLICIES or not 0<=max_fit_failure<=1:
        raise ValueError("fixed risk policy")
    table=risk_table(nested,tolerance)
    compact=policy=="cost_compact"
    budget=nested.final.compact_budget if compact else nested.final.full_budget
    candidates=("mean","rank_small")if compact else MODELS
    eligible=tuple(name for name in candidates if table[name].fail_rate<=max_fit_failure
                   and table[name].map_bytes<=budget)
    if not eligible:
        return FitDecision("fit_refused",None,policy,(),None,budget,max_fit_failure)
    best=min((table[n]for n in eligible),key=lambda q:(q.loss,q.map_bytes,q.multiply_adds,q.model))
    if policy=="risk_best_full":
        chosen=best
    else:
        near=[table[n]for n in eligible if table[n].loss<=best.loss+best.loss_se]
        chosen=min(near,key=lambda q:(q.map_bytes,q.multiply_adds,q.loss,q.model))
    return FitDecision("candidate_only",chosen.model,policy,eligible,chosen,budget,max_fit_failure)


@dataclass(frozen=True)
class Qualification:
    status:str
    served:int
    correct:int
    total:int
    cal_groups:int
    support_cal_groups:int
    cal_max:float|None
    support_max:float|None
    execution_permitted:bool=field(default=False,init=False)


def qualify(family,name,*,tolerance,cal_x,cal_y,cal_groups,held_x,held_y,held_groups,min_cal_groups,
            support_x=None,support_y=None,support_groups=None):
    """One selected model receives one independent CAL budget. No model retry."""
    total=len(held_x)
    if len(cal_x)!=len(cal_y)or len(cal_x)!=len(cal_groups)or total!=len(held_y)or total!=len(held_groups):
        raise ValueError("one group identity per CAL/HELD pair")
    if support_x is not None and (support_y is None or support_groups is None
                                  or len(support_x)!=len(support_y)or len(support_x)!=len(support_groups)):
        raise ValueError("complete support CAL group pairing")
    fit_groups=set(family.fit_group_ids);cgroups=set(cal_groups);hgroups=set(held_groups)
    sgroups=set(support_groups)if support_groups is not None else set()
    # Direct edge CAL and support-context CAL may be paired views of the
    # same CAL participants (not independent votes). Both must be
    # independent of FIT and HELD; no participant may cross those splits.
    if fit_groups&(cgroups|hgroups|sgroups)or hgroups&(cgroups|sgroups):
        return Qualification("dependent_cal_or_held",0,0,total,len(cgroups),len(sgroups),None,None)
    if name is None:
        return Qualification("fit_refused",0,0,total,len(set(cal_groups)),
                             len(set(support_groups))if support_groups is not None else 0,None,None)
    ce=family.errors(name,cal_x,cal_y)
    support=None if support_x is None else family.errors(name,support_x,support_y)
    nc=len(set(cal_groups));ns=0 if support_groups is None else len(set(support_groups))
    cm=float(np.max(ce))if len(ce)else None
    sm=float(np.max(support))if support is not None and len(support)else None
    if nc<min_cal_groups or (support is not None and ns<min_cal_groups):
        return Qualification("insufficient_independent_cal",0,0,total,nc,ns,cm,sm)
    if cm is None or cm>tolerance or (support is not None and (sm is None or sm>tolerance)):
        return Qualification("cal_refused_no_retry",0,0,total,nc,ns,cm,sm)
    he=family.errors(name,held_x,held_y)
    return Qualification("qualified_candidate_only",len(he),int(np.sum(he<=tolerance)),
                         total,nc,ns,cm,sm)
