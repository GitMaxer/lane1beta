"""Experimental target-blind, calibrated native CA3 transient read rule.

A bounded detached trajectory is observed before requesting a real native
read window. No label, bank lookup, candidate token or logits enter the
runtime rule. This deliberately does not claim a computational saving:
the full diagnostic trajectory and selected real native read both execute.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import numpy as np

_ACTIVE=ContextVar('cam_adaptive_ca3_read',default=None)
FEATURES=('iteration_fraction','load_per_cell','cue_agreement','amplitude','signed_cue_alignment',
          'flip_fraction','delta_rms','load_x_iteration','load_x_amplitude')


def trajectory_features(states,load_per_cell):
    """[iteration,query,feature] from actual observed state geometry only."""
    a=np.asarray(states,dtype=np.float64)
    if a.ndim==2:a=a[:,None,:]
    if (a.ndim!=3 or not 2<=len(a)<=33 or not 1<=a.shape[1]<=256 or not a.shape[2]
        or not np.isfinite(a).all() or type(load_per_cell) not in (int,float)
        or not math.isfinite(load_per_cell) or not 0<=load_per_cell<=64):
        raise ValueError('Bounded finite native CA3 observations required')
    q=a[0];b=2*(q>0)-1;prev=a[:-1];now=a[1:]
    # Plain signed cue and trajectory observations; no learned bank read.
    frac=np.broadcast_to(np.arange(1,len(a),dtype=np.float64)[:,None]/(len(a)-1),now.shape[:2])
    load=np.full_like(frac,load_per_cell)
    agree=((now>0)==(q>0)).mean(-1)
    amp=np.abs(now).mean(-1);align=(now*b).mean(-1)
    flip=((now>0)!=(prev>0)).mean(-1);delta=np.sqrt(((now-prev)**2).mean(-1))
    return np.stack((frac,load,agree,amp,align,flip,delta,load*frac,load*amp),axis=-1)


@dataclass(frozen=True)
class AdaptiveCA3Rule:
    mean:tuple
    scale:tuple
    weight:tuple
    intercept:float
    fallback_step:int
    advantage:float=.02
    def __post_init__(self):
        seq=(self.mean,self.scale,self.weight)
        if (any(type(x) is not tuple or len(x)!=len(FEATURES) or any(type(v) not in (int,float) or not math.isfinite(v) for v in x) for x in seq)
            or any(v<=0 for v in self.scale) or type(self.intercept) not in (int,float) or not math.isfinite(self.intercept)
            or type(self.fallback_step) is not int or not 1<=self.fallback_step<=32
            or type(self.advantage) not in (int,float) or not math.isfinite(self.advantage) or not 0<=self.advantage<=1):
            raise ValueError('Invalid immutable CA3 rule')

    def choose(self,features):
        x=np.asarray(features,dtype=np.float64)
        if x.ndim!=3 or x.shape[-1]!=len(FEATURES) or not 1<=len(x)<=32 or not np.isfinite(x).all():
            raise ValueError('Invalid target-blind feature matrix')
        score=(x-np.asarray(self.mean))/np.asarray(self.scale)@np.asarray(self.weight)+self.intercept
        if not np.isfinite(score).all():raise ValueError('Nonfinite CA3 read score')
        default=min(self.fallback_step,len(x))-1
        best=np.argmax(score,axis=0);j=np.arange(x.shape[1])
        improvement=score[best,j]-score[default,j]
        steps=np.where(improvement>self.advantage,best,default)+1
        return steps,dict(fallback_step=default+1,proposed_step=(best+1).tolist(),advantage=improvement.tolist(),score=score.tolist(),selected_step=steps.tolist())


def fit_read_rule(features,accuracy,*,ridge,fallback_step,advantage):
    """Detached TRAIN-only regression; caller owns split provenance."""
    X=np.asarray(features,dtype=np.float64);y=np.asarray(accuracy,dtype=np.float64)
    if (X.ndim!=2 or X.shape[1]!=len(FEATURES) or y.shape!=(len(X),) or not len(X)
        or len(X)>500000 or not np.isfinite(X).all() or not np.isfinite(y).all() or np.any((y<0)|(y>1))
        or type(ridge) not in (int,float) or not math.isfinite(ridge) or ridge<=0):
        raise ValueError('Bounded TRAIN accuracy/features required')
    mu=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-10,sd,1.)
    z=(X-mu)/sd;intercept=float(y.mean());w=np.linalg.solve(z.T@z/len(X)+ridge*np.eye(X.shape[1]),z.T@(y-intercept)/len(X))
    return AdaptiveCA3Rule(tuple(mu.tolist()),tuple(sd.tolist()),tuple(w.tolist()),intercept,fallback_step,advantage)


@contextmanager
def adaptive_read_trial(owner,rule,*,core=None,disposable=False):
    """Exactly one isolated owner, or exact native read-only Flat receiver."""
    from ziwago.memory.hippocampus import Hippocampus
    from .cam_policy import _ACTIVE as fixed
    if (type(rule) is not AdaptiveCA3Rule or not isinstance(owner,Hippocampus)
        or _ACTIVE.get() is not None or fixed.get() is not None or disposable is not True):
        raise ValueError('Explicit exact disposable CA3 read scope required')
    if core is not None and (getattr(getattr(core.life,'hippo',None),'episodic',None) is not owner
            or int(getattr(core,'_evaluation_depth',0))<=0 or core.life.training_active):
        raise ValueError('Adaptive Flat read requires exact read-only owner')
    report=[]
    token=_ACTIVE.set((owner,rule,core,report))
    try:yield report
    finally:_ACTIVE.reset(token)


def adaptive_steps_if_scoped(owner,cue,cue_gain,nominal_steps,read_steps):
    r=_ACTIVE.get()
    if r is None or r[0] is not owner:return read_steps
    if r[2] is not None and (int(getattr(r[2],'_evaluation_depth',0))<=0 or r[2].life.training_active):
        raise RuntimeError('Adaptive read outside read-only receiver')
    from .cam_policy import _ACTIVE as fixed
    if read_steps!=nominal_steps or fixed.get() is not None:raise RuntimeError('No stacked CA3 read control')
    if cue.device.type!='cpu' or cue.ndim not in (1,2) or (cue.ndim==2 and cue.shape[0]!=1):
        raise ValueError('Adaptive native study requires one finite CPU cue')
    from .cam_retrieval import native_ca3_trajectory
    states=native_ca3_trajectory(owner,cue,cue_gain,max_steps=32)
    if len(states)!=nominal_steps+1:raise RuntimeError('Adaptive nominal window mismatch')
    feats=trajectory_features(states.detach().cpu().numpy(),float(owner.n_stored/owner.cfg.n_ca3))
    selected,receipt=r[1].choose(feats);step=int(selected[0])
    from ziwago.organism.trainer_handoff import data_sha256
    receipt.update(nominal_steps=nominal_steps,selected_step=step,query_sha256=data_sha256(cue),
                   expected_binary_sha256=data_sha256((states[step]>0).float()),trajectory_steps=nominal_steps,
                   target_blind=True,extra_trajectory_computation=True,feature_rows=feats[:,0,:].tolist())
    r[3].append(receipt)
    return step
