"""Experimental target-blind per-bit CA3 cue correction from actual read trajectory.

Only binary CPU cue domains calibrated on detached synthetic banks. The native
recurrence is executed exactly once, with scoped state observation. A guarded
output is a hybrid of cue and observed candidate flips, not a pure attractor.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import base64
import numpy as np
import torch

_ACTIVE=ContextVar("cam_ca3_bitguard",default=None)
FEATURES=("cue_bit","load","cue_density","first_flip_margin","last_flip_margin","mean_flip_margin",
          "max_flip_margin","flip_frequency","first_flip","last_flip","global_first_flip_fraction",
          "global_last_flip_fraction","mean_trajectory_amplitude","relative_best_margin","load_x_frequency",
          "load_x_margin","cue_bit_x_margin")


def flip_features(states,load):
    """[query, bit, feature], candidates; only actual cue and trajectory."""
    a=np.asarray(states,dtype=np.float64)
    if a.ndim==2:a=a[:,None,:]
    if (a.ndim!=3 or not 2<=len(a)<=33 or not 1<=a.shape[1]<=256 or not 1<=a.shape[2]<=256
        or not np.isfinite(a).all() or type(load) not in (int,float) or not math.isfinite(load) or not 0<=load<=64):
        raise ValueError("Bounded finite CA3 trajectory required")
    if not np.all((a[0]==0)|(a[0]==1)):raise ValueError("Bitguard requires binary calibrated cue")
    q=a[0]>0;now=a[1:];flip=(now>0)!=q[None];signed=-(2*q.astype(float)-1)[None]*now
    b=q.astype(float);ones=np.ones_like(b)
    first=signed[0];last=signed[-1];avg=signed.mean(0);best=signed.max(0);freq=flip.mean(0)
    f1=flip[0].astype(float);f2=flip[-1].astype(float)
    dens=b.mean(-1,keepdims=True)*ones
    g1=f1.mean(-1,keepdims=True)*ones;g2=f2.mean(-1,keepdims=True)*ones
    amp=np.abs(now).mean((0,2))[:,None]*ones
    relative=best-best.mean(-1,keepdims=True)
    return np.stack((b,ones*load,dens,first,last,avg,best,freq,f1,f2,g1,g2,amp,relative,
                     load*freq,load*best,b*best),axis=-1),flip.any(0)


@dataclass(frozen=True)
class BitGuardRule:
    mean:tuple
    scale:tuple
    weight:tuple
    intercept:float
    threshold:float
    width:int=64
    min_load:float=.125
    max_load:float=.5
    def __post_init__(self):
        seq=(self.mean,self.scale,self.weight)
        if (any(type(x) is not tuple or len(x)!=len(FEATURES) or any(type(v) not in (int,float) or not math.isfinite(v) for v in x) for x in seq)
            or any(v<=0 for v in self.scale) or type(self.width) is not int or not 1<=self.width<=256
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.intercept,self.threshold,self.min_load,self.max_load))
            or not 0<=self.min_load<=self.max_load<=64 or not .5<=self.threshold<=2.):
            raise ValueError("Invalid immutable bitguard calibration")
    def score(self,x):
        a=np.asarray(x,dtype=np.float64)
        if a.ndim<2 or a.shape[-1]!=len(FEATURES) or not np.isfinite(a).all():raise ValueError("Invalid bitguard features")
        score=(a-np.asarray(self.mean))/np.asarray(self.scale)@np.asarray(self.weight)+self.intercept
        if not np.isfinite(score).all():raise ValueError("Nonfinite bitguard score")
        return score
    def choose(self,states,load):
        x,candidate=flip_features(states,load)
        if x.shape[1]!=self.width or not self.min_load<=load<=self.max_load:
            raise ValueError("Bitguard outside calibrated width/load")
        score=self.score(x)
        return candidate&(score>self.threshold),candidate,score,x


def fit_flip_rule(features,target_error,*,ridge,width=64,min_load=.125,max_load=.5):
    """Detached TRAIN-only least squares score of whether the cue bit is wrong."""
    X=np.asarray(features,dtype=np.float64);y=np.asarray(target_error,dtype=np.float64)
    if (X.ndim!=2 or X.shape[1]!=len(FEATURES) or y.shape!=(len(X),) or not 1<=len(X)<=500000
        or not np.isfinite(X).all() or not np.all((y==0)|(y==1))
        or type(ridge) not in (int,float) or not math.isfinite(ridge) or ridge<=0):
        raise ValueError("Bounded TRAIN candidate/target data required")
    mu=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-10,sd,1.)
    z=(X-mu)/sd;intercept=float(y.mean())
    w=np.linalg.solve(z.T@z/len(X)+ridge*np.eye(X.shape[1]),z.T@(y-intercept)/len(X))
    return BitGuardRule(tuple(mu.tolist()),tuple(sd.tolist()),tuple(w.tolist()),intercept,.5,width,min_load,max_load)


@contextmanager
def bitguard_trial(owner,rule,*,disposable=False,core=None):
    from ziwago.memory.hippocampus import Hippocampus
    from .cam_policy import _ACTIVE as fixed
    from .cam_adaptive_ca3 import _ACTIVE as adaptive
    if (type(owner) is not Hippocampus or type(rule) is not BitGuardRule or disposable is not True
        or any(x.get() is not None for x in (_ACTIVE,fixed,adaptive))):
        raise ValueError("Explicit non-stacked disposable native bitguard scope required")
    if core is not None and (getattr(getattr(core.life,"hippo",None),"episodic",None) is not owner
            or int(getattr(core,"_evaluation_depth",0))<=0 or core.life.training_active):
        raise ValueError("Bitguard requires exact read-only Flat owner")
    report=[];token=_ACTIVE.set((owner,rule,core,report))
    try:yield report
    finally:_ACTIVE.reset(token)


def capture_if_scoped(owner,cue,nominal_steps,read_steps):
    r=_ACTIVE.get()
    if r is None or r[0] is not owner:return None
    if r[2] is not None and (int(getattr(r[2],"_evaluation_depth",0))<=0 or r[2].life.training_active):
        raise RuntimeError("Bitguard outside exact read-only Flat owner")
    from .cam_policy import _ACTIVE as fixed
    from .cam_adaptive_ca3 import _ACTIVE as adaptive
    if fixed.get() is not None or adaptive.get() is not None or read_steps!=nominal_steps:
        raise RuntimeError("No stacked native CA3 read control")
    rule=r[1];load=float(owner.n_stored/owner.cfg.n_ca3)
    reason=None
    if cue.device.type!="cpu" or cue.dtype!=torch.float32 or torch.is_autocast_enabled("cpu") or cue.ndim not in (1,2) or (cue.ndim==2 and cue.shape[0]!=1):
        reason="unsupported_query_shape_or_device"
    elif cue.shape[-1]!=rule.width or not rule.min_load<=load<=rule.max_load or not 1<=nominal_steps<=32:
        reason="outside_calibrated_width_load_or_steps"
    elif not bool(((cue==0)|(cue==1)).all()):reason="nonbinary_native_cue"
    elif not .25<=float(cue.mean())<=.75:reason="outside_calibrated_cue_density"
    if reason:
        r[3].append(dict(source="native_unmodified",reason=reason,load=load,nominal_steps=nominal_steps))
        return None
    return [cue.detach().clone()]


def correct_if_captured(owner,cue,capture,binary):
    if capture is None:return binary
    r=_ACTIVE.get()
    if r is None or r[0] is not owner:raise RuntimeError("Bitguard native capture owner mismatch")
    from ziwago.organism.trainer_handoff import data_sha256
    states=torch.stack(capture)
    if not torch.equal((states[-1]>0).float(),binary):
        raise RuntimeError("Bitguard captured native terminal recurrence mismatch")
    load=float(owner.n_stored/owner.cfg.n_ca3)
    array=states.detach().cpu().numpy()
    flip,candidates,scores,_=r[1].choose(array,load)
    mask=torch.from_numpy(flip.reshape(tuple(cue.shape)))
    raw=cue>0
    output=torch.logical_xor(raw,mask).float()
    # Candidate flips are evidenced by at least one actual native iterate.
    cand=np.flatnonzero(candidates[0]);selected=np.flatnonzero(flip[0])
    r[3].append(dict(source="guarded_cue",load=load,nominal_steps=len(capture)-1,
        raw_bits=raw.flatten().int().tolist(),actual_terminal_bits=binary.flatten().int().tolist(),
        candidate_bits=cand.tolist(),selected_bits=selected.tolist(),
        trajectory_shape=list(array.shape),trajectory_fp32_base64=base64.b64encode(array.astype("<f4",copy=False).tobytes()).decode("ascii"),
        candidate_scores=scores[0,cand].tolist(),
        guarded_bits=output.flatten().int().tolist(),output_sha256=data_sha256(output),
        target_blind=True,extra_trajectory_computation=False))
    owner.last_ca3_metrics["cam_bitguard_candidate_bits"]=int(len(cand))
    owner.last_ca3_metrics["cam_bitguard_selected_bits"]=int(len(selected))
    return output
