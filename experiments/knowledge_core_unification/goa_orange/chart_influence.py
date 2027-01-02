"""Leave-whole-FIT-witness-group geometric influence and CAL reliability.

A perturbation score estimates numeric instability, not witness
truth/causality or fact authority. Repeated rows remain one group vote.
Hyperparameters selected from FIT and fixed for leave-group perturbation;
fold scaling excludes omitted groups. Independent CAL calibrates a single
predeclared score gate, never HELD labels. Unknown target complements of
ranked maps remain diagnostic-only, not observations.
"""
from __future__ import annotations

from dataclasses import dataclass,field
import numpy as np
from .benchmark_hapt_cross_space import angles
from .benchmark_wisdm_interspace import weights,moments,grouped_select,fit_ridge,row_error
from .rank_selection_fast import select_rank_family_fast
from .reduced_rank_interspace import fit_family,RankMap

MODELS=("mean","full","rank")
SCORES=("influence","euclidean","leverage","local_fit_error")

@dataclass(frozen=True)
class Affine:
    M:np.ndarray
    t:np.ndarray
    def predict(self,x):return x@self.M+self.t

@dataclass(frozen=True)
class NumericMap:
    model:object
    xm:np.ndarray
    xs:np.ndarray
    ym:np.ndarray
    ys:np.ndarray
    def predict(self,x):
        return self.model.predict((x-self.xm)/self.xs)*self.ys+self.ym

def _scale(X,Y,g,task,reference=None):
    if task=="hapt":
        return np.zeros(X.shape[1]),np.ones(X.shape[1]),np.zeros(Y.shape[1]),np.ones(Y.shape[1])
    if reference is not None:X,Y,g=reference
    w=weights(g);return (*moments(X,w),*moments(Y,w))

def _fit(X,Y,g,task,kind,rank,reference=None,fraction=None):
    xm,xs,ym,ys=_scale(X,Y,g,task,reference)
    x,y=(X-xm)/xs,(Y-ym)/ys
    if kind=="mean":
        model=Affine(np.zeros((x.shape[1],y.shape[1])),weights(g)@y);f=0.
    elif kind=="full":
        if fraction is None:M,t,f=grouped_select(x,y,g)
        else:M,t=fit_ridge(x,y,g,fraction);f=fraction
        model=Affine(M,t)
    else:
        if fraction is None:
            model=select_rank_family_fast(x,y,g,ranks=(rank,)).selection.best_rank;f=model.fraction
        else:model=fit_family(x,y,g,ranks=(rank,),fractions=(fraction,))[rank,fraction];f=fraction
    return NumericMap(model,xm,xs,ym,ys),f

def _error(task,p,y,ys):
    return angles(p,y)if task=="hapt" else row_error(p/ys,y/ys)

def direction_stability(base,folds):
    """Minimum represented energy of each base direction across fold rowspaces.

    Physical/scaled target basis alignment uses each fold's own target
    scaling. This is span stability, independent of arbitrary basis sign
    or order. It is not correctness of any individual feature.
    """
    if not isinstance(base.model,RankMap):return ()
    # Q rows represent directions in base normalized target space. Fold
    # directions expressed in the same space before independent QR/SVD.
    Q=base.model.Q
    if not len(Q):return ()
    retained=[]
    for f in folds:
        R=f.model.Q*(f.ys/base.ys)[None,:]
        if len(R):
            _,s,Vt=np.linalg.svd(R,full_matrices=False)
            R=Vt[s>1e-12*s[0]]
            retained.append(np.sum((Q@R.T)**2,axis=1))
        else:retained.append(np.zeros(len(Q)))
    return tuple(map(float,np.clip(np.min(retained,axis=0),0.,1.)))

@dataclass(frozen=True)
class InfluenceModel:
    base:NumericMap
    folds:tuple[NumericMap,...]
    task:str
    kind:str
    fit_groups:tuple
    source_rows:tuple[np.ndarray,...]
    fold_group_errors:tuple[float,...]
    leverage_inverse:np.ndarray
    leverage_center:np.ndarray
    fraction:float
    direction_support:tuple[float,...]
    direction_fit_scale:tuple[float,...]
    execution_permitted:bool=field(default=False,init=False)

    def errors(self,X,Y):
        return _error(self.task,self.base.predict(np.asarray(X)),np.asarray(Y),self.base.ys)

    def scores(self,X):
        x=np.asarray(X,dtype=float);p=self.base.predict(x)
        pred=np.stack([m.predict(x)for m in self.folds])
        # Whole-group deletion jackknife perturbation. For HAPT use
        # angular changes from the full-model diagnostic direction; for
        # standardized WISDM use RMS of fold predictions around their mean.
        if self.task=="hapt":
            perturb=np.stack([angles(a,p)for a in pred])
            influence=np.sqrt((len(pred)-1)/len(pred)*np.sum(perturb**2,axis=0))
        else:
            d=(pred-pred.mean(0))/self.base.ys
            influence=np.sqrt((len(pred)-1)/len(pred)*np.sum(np.mean(d*d,axis=-1),axis=0))
        scaled=(x-self.base.xm)/self.base.xs
        distances=np.stack([np.min(np.sqrt(np.mean((scaled[:,None,:]-r[None,:,:])**2,axis=2)),axis=1)
                            for r in self.source_rows],axis=1)
        nearest=np.min(distances,axis=1)
        centered=scaled-self.leverage_center
        leverage=np.sqrt(np.maximum(0.,np.einsum("ni,ij,nj->n",centered,self.leverage_inverse,centered)))
        # Strong FIT-only local expected error baseline from 3 nearest
        # independent held-out FIT groups, not repeated rows as votes.
        inds=np.argsort(distances,axis=1,kind="stable")[:,:min(3,len(self.folds))]
        local=np.mean(np.asarray(self.fold_group_errors)[inds],axis=1)
        return dict(influence=influence,euclidean=nearest,leverage=leverage,local_fit_error=local)

def fit_influence(X,Y,groups,*,task,kind,rank=2,scale_reference=None):
    X,Y,g=np.asarray(X,float),np.asarray(Y,float),np.asarray(groups)
    unique=tuple(sorted(set(g)))
    if (task not in ("hapt","wisdm")or kind not in MODELS or X.ndim!=2 or Y.ndim!=2
        or len(X)!=len(Y)or g.shape!=(len(X),)or len(unique)<5 or not np.isfinite(X).all()
        or not np.isfinite(Y).all()or not 1<=rank<=min(X.shape[1],Y.shape[1])):
        raise ValueError("bounded independent FIT inputs")
    if scale_reference is not None:
        rx,ry,rg=(np.asarray(a)for a in scale_reference)
        if task!="wisdm" or not set(g)<=set(rg)or rx.shape[1]!=X.shape[1]or ry.shape[1]!=Y.shape[1]:
            raise ValueError("FIT-only shared scale reference")
    base,f=_fit(X,Y,g,task,kind,rank,scale_reference)
    folds=[];rows=[];loss=[]
    for u in unique:
        keep=g!=u
        ref=None if scale_reference is None else (rx[rg!=u],ry[rg!=u],rg[rg!=u])
        m,_=_fit(X[keep],Y[keep],g[keep],task,kind,rank,ref,fraction=f)
        folds.append(m);rows.append((X[~keep]-base.xm)/base.xs)
        loss.append(float(np.mean(_error(task,m.predict(X[~keep]),Y[~keep],base.ys))))
    # Strong source leverage score with fixed regularization floor. Source
    # geometry shares the same FIT standardization, independent of labels.
    z=(X-base.xm)/base.xs;w=weights(g);mu=w@z;center=z-mu
    G=(center*np.sqrt(w)[:,None]).T@(center*np.sqrt(w)[:,None]);d=G.shape[0]
    scale=max(1e-12,float(np.trace(G)/d));inv=np.linalg.inv(G+max(.01,f)*scale*np.eye(d))
    ids=tuple(sorted(set(g)|set(scale_reference[2] if scale_reference is not None else ())))
    if isinstance(base.model,RankMap) and base.model.effective_rank:
        yy=(Y-base.ym)/base.ys;z=yy@base.model.Q.T;mu_y=w@z
        direction_scale=tuple(map(float,np.maximum(1e-12,np.sqrt(w@((z-mu_y)**2)))))
    else:direction_scale=()
    return InfluenceModel(base,tuple(folds),task,kind,ids,tuple(rows),tuple(loss),inv,mu,f,
                          direction_stability(base,folds),direction_scale)

@dataclass(frozen=True)
class ReliabilityGate:
    status:str
    threshold:float|None
    empirical_cal_failure:float|None
    selected_cal_groups:int
    selected_cal_rows:int
    all_cal_groups:int
    coverage_budget:float|None
    execution_permitted:bool=field(default=False,init=False)

def calibrate_gate(scores,errors,groups,*,tolerance,min_groups,max_failure=.10,
                   coverages=(.25,.5,.75,1.)):
    """CAL-only predeclared group-balanced coverage grid; no retry on HELD.

    Empirical calibration failure is not a probabilistic guarantee.
    Threshold includes all ties; group counts are unique independent
    components, each with equal contribution across selected rows.
    """
    s,e,g=np.asarray(scores,float),np.asarray(errors,float),np.asarray(groups)
    if (s.ndim!=1 or e.shape!=s.shape or g.shape!=s.shape or not np.isfinite(s).all()
        or not np.isfinite(e).all()or not np.isfinite(tolerance)or tolerance<=0
        or type(min_groups)is not int or min_groups<2 or not 0<=max_failure<=1
        or not coverages or any(not 0<c<=1 for c in coverages)):
        raise ValueError("finite independent CAL score/error/group rows")
    n=len(set(g))
    if n<min_groups:return ReliabilityGate("insufficient_independent_cal",None,None,0,0,n,None)
    order=np.argsort(s,kind="stable");w=weights(g)[order];cum=np.cumsum(w)
    eligible=[]
    for budget in coverages:
        j=min(len(s)-1,int(np.searchsorted(cum,budget,side="left")))
        threshold=float(s[order[j]]);sel=s<=threshold;unique=set(g[sel])
        if len(unique)<min_groups:continue
        fails=float(weights(g[sel])@(e[sel]>tolerance))
        if fails<=max_failure+1e-15:
            eligible.append(ReliabilityGate("calibrated_candidate_only",threshold,fails,len(unique),
                                            int(np.sum(sel)),n,float(budget)))
    return max(eligible,key=lambda a:(a.selected_cal_rows,a.coverage_budget))if eligible else ReliabilityGate(
        "cal_refused_no_retry",None,None,0,0,n,None)

def qualify_influence(model,score_name,cal_x,cal_y,cal_g,held_x,held_y,held_g,*,tolerance,min_groups,max_failure=.10):
    if score_name not in SCORES:raise ValueError("fixed uncertainty score")
    if set(model.fit_groups)&(set(cal_g)|set(held_g))or set(cal_g)&set(held_g):
        return ReliabilityGate("dependent_cal_or_held",None,None,0,0,len(set(cal_g)),None),np.zeros(len(held_x),bool)
    gate=calibrate_gate(model.scores(cal_x)[score_name],model.errors(cal_x,cal_y),cal_g,
                        tolerance=tolerance,min_groups=min_groups,max_failure=max_failure)
    selected=np.zeros(len(held_x),bool)if gate.threshold is None else model.scores(held_x)[score_name]<=gate.threshold
    return gate,selected
