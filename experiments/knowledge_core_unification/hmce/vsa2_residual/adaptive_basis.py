"""Source-disjoint candidate rank selection for the real residual subspace.

This selects a basis version before M acquires evidence. Updating an admitted
Theta requires a new generation and independent M requalification.
"""
from dataclasses import dataclass
import numpy as np
from .residual_operator import Theta, canonical


@dataclass(frozen=True)
class RankProbe:
    rank:int
    status:str
    fit_relative:float|None
    selection_relative:float|None
    worst_selection:float|None


@dataclass(frozen=True,eq=False)
class Choice:
    status:str
    theta:Theta|None
    probes:tuple
    execution_permitted:bool=False


def select_theta(width,ranks,fit_pairs,selection_pairs,*,prior_selection=(),relative=.02,worst=.10):
    if (type(width) is not int or width not in (256,512)
            or type(ranks) not in (list,tuple) or not ranks
            or any(type(r) is not int or not 1<=r<=32 for r in ranks)
            or len(set(ranks))!=len(ranks)):
        raise ValueError('fixed supported rank candidates required')
    if not all(type(v) in (float,int) and np.isfinite(v) and 0<v<1 for v in (relative,worst)):
        raise ValueError('bounded rank evidence thresholds')
    if worst<relative:raise ValueError('worst-case threshold below aggregate')
    if (type(fit_pairs) not in (list,tuple) or type(selection_pairs) not in (list,tuple)
            or not max(ranks)+1<=len(fit_pairs)<=4096 or not max(8,max(ranks)+1)<=len(selection_pairs)<=4096):
        raise ValueError('bounded independent fit/selection rows required')
    if type(prior_selection) not in (list,tuple) or len(prior_selection)>4096:
        raise ValueError('bounded prior model-selection receipt inventory')
    fit=tuple(canonical(p,width) for p in fit_pairs)
    sel=tuple(canonical(p,width) for p in selection_pairs)
    prior=tuple(canonical(p,width) for p in prior_selection)
    # Prior failed model-selection groups remain excluded from M but are not
    # reused as new selection or fitting data after an adaptive acquisition.
    allrows=fit+sel+prior
    groups=tuple(p.group for p in allrows);sources=tuple(p.source for p in allrows)
    cues=tuple(p.cue_pin for p in allrows)
    if any(len(set(xs))!=len(allrows) for xs in (groups,sources,cues)):
        raise ValueError('fit/selection sources, groups, and exact cues must be disjoint')
    fit=sorted(fit,key=lambda p:p.pin);sel=sorted(sel,key=lambda p:p.pin)
    x=np.stack([p.y-p.x for p in fit]);y=np.stack([p.y-p.x for p in sel])
    _,s,v=np.linalg.svd(x,full_matrices=False)
    fit_norm=float(np.square(x).sum()); sel_norm=float(np.square(y).sum())
    if fit_norm<=1e-12 or sel_norm<=1e-12:
        return Choice('no_residual_evidence',None,())
    probes=[];chosen=None
    for rank in sorted(ranks):
        if s[rank-1]<=max(1e-12,s[0]*1e-6):
            probes.append(RankProbe(rank,'unsupported_rank',None,None,None))
            continue
        u=v[:rank].T.copy()
        fp=x-(x@u)@u.T
        sp=y-(y@u)@u.T
        fe=float(np.square(fp).sum()/fit_norm)
        se=float(np.square(sp).sum()/sel_norm)
        per=np.square(sp).sum(1)/np.maximum(np.square(y).sum(1),1e-12)
        we=float(np.max(per))
        passed=fe<=relative and se<=relative and we<=worst
        probes.append(RankProbe(rank,'passed' if passed else 'residual_uncovered',fe,se,we))
        if passed and chosen is None:
            for i in range(rank):
                if u[np.argmax(np.abs(u[:,i])),i]<0:u[:,i]*=-1
            # Selection identities participate in Theta's exclusion inventory:
            # no M fit/validation reuses these model-selection witnesses.
            chosen=Theta(width,u,groups,sources,cues)
    return Choice('selected' if chosen is not None else 'uncovered',chosen,tuple(probes))
