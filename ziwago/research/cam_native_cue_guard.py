"""Experimental native continuous-cue reliability guard, no target at read time.

Calibrated using earlier actual native CA3 writer codes and independent
source/query cohorts. Runtime only sees the physical cue and its trajectory.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import base64,math
import numpy as np
import torch
from .cam_ca3_bitguard import flip_features,FEATURES

_SCOPE=ContextVar("cam_native_cue_guard",default=None)
NFEATURES=len(FEATURES)+2

def physical_features(cue,trajectory,load):
    if (type(cue) is not torch.Tensor or cue.dtype!=torch.float32 or cue.device.type!="cpu" or cue.shape!=(1,128)
        or not bool(torch.isfinite(cue).all()) or not bool(cue.max()>cue.min()) or not .125<=load<=.75
        or type(trajectory) is not torch.Tensor or trajectory.ndim!=3 or trajectory.shape[1:]!=cue.shape or not 1<=len(trajectory)<=32):
        raise ValueError("Exact bounded native continuous cue")
    raw=(cue>=cue.mean()).float()  # native _binarize threshold for single physical row
    state=torch.cat((raw.unsqueeze(0),trajectory),dim=0).numpy()
    X,candidates=flip_features(state,load)
    center=cue.double().numpy()-float(cue.mean());scale=max(1e-12,float(np.sqrt((center*center).mean())))
    margin=center/scale
    X=np.concatenate((X,margin[...,None],np.abs(margin)[...,None]),axis=-1)
    return raw,X,candidates

@dataclass(frozen=True)
class NativeCueRule:
    mean:tuple
    scale:tuple
    weights:tuple
    intercept:float
    threshold:float
    enabled:bool=True
    def __post_init__(self):
        if (any(type(x) is not tuple or len(x)!=NFEATURES or any(type(v) not in (int,float) or not math.isfinite(v) for v in x) for x in (self.mean,self.scale,self.weights))
            or any(v<=0 for v in self.scale) or not all(type(v) in (int,float) and math.isfinite(v) for v in (self.intercept,self.threshold))
            or not .5<=self.threshold<=2. or type(self.enabled) is not bool):raise ValueError("Bounded locked native physical cue rule")
    def score(self,X):
        return (X-np.asarray(self.mean))/np.asarray(self.scale)@np.asarray(self.weights)+self.intercept

def fit_rule(X,y,ridge):
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if (X.ndim!=2 or X.shape[1]!=NFEATURES or y.shape!=(len(X),) or not 1<=len(X)<=500000
        or not np.isfinite(X).all() or not np.all((y==0)|(y==1)) or not 0<ridge<=1.):raise ValueError("Bounded prior actual calibration")
    mean=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-10,sd,1.);Z=(X-mean)/sd;bias=float(y.mean())
    w=np.linalg.solve(Z.T@Z/len(X)+ridge*np.eye(NFEATURES),Z.T@(y-bias)/len(X))
    return NativeCueRule(tuple(mean.tolist()),tuple(sd.tolist()),tuple(w.tolist()),bias,.5)

@contextmanager
def native_cue_trial(owner,*,mode,rule=None,disposable=False):
    from .cam_ca3_bitguard import _ACTIVE as bit
    from .cam_policy import _ACTIVE as fixed
    from .cam_adaptive_ca3 import _ACTIVE as adaptive
    from .cam_ca3_auto_writer import _SCOPE as writer,auto_owner_sha
    from .cam_sensory_anchor import _unstacked
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(owner) is not Hippocampus or disposable is not True or mode not in ("capture","guard")
        or (mode=="guard" and type(rule) is not NativeCueRule) or (mode=="capture" and rule is not None)
        or any(x.get() is not None for x in (_SCOPE,bit,fixed,adaptive,writer)) or not _unstacked()
        or owner.cfg.n_ca3!=128 or owner.w_ca3.device.type!="cpu" or owner.w_ca3.dtype!=torch.float32):
        raise ValueError("Exact disposable native physical cue scope")
    fixed_weights=data_sha256([owner.w_ca3,owner.w_ca3_assoc,owner.w_ca3_seq]);rows=[]
    s=dict(owner=owner,mode=mode,rule=rule,rows=rows,pending=None,start=owner.tick_n)
    tok=_SCOPE.set(s)
    try:
        yield rows
        if s["pending"] is not None or len(rows)!=owner.tick_n-s["start"] or data_sha256([owner.w_ca3,owner.w_ca3_assoc,owner.w_ca3_seq])!=fixed_weights:
            raise RuntimeError("Incomplete actual native read or changed weight")
    finally:_SCOPE.reset(tok)

def begin_cue_read_if_scoped(owner,learn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return
    if learn or s["pending"] is not None or owner.tick_n!=s["start"]+len(s["rows"]):raise ValueError("Actual read-only native CA3 tick required")
    s["pending"]=owner.tick_n+1

def continuous_capture_if_scoped(owner,cue,nominal,steps):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    if s["pending"]!=owner.tick_n or steps!=nominal or not 1<=steps<=32:raise RuntimeError("Exact actual native cue capture tick")
    return [cue.detach().clone()]

def finish_cue_if_scoped(owner,cue,capture,binary):
    if capture is None:return binary
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner or s["pending"]!=owner.tick_n:raise RuntimeError("Actual native cue owner mismatch")
    from ziwago.organism.trainer_handoff import data_sha256
    trace=torch.stack(capture[1:]);raw,X,candidate=physical_features(capture[0],trace,float(owner.n_stored/owner.cfg.n_ca3))
    if not torch.equal((trace[-1]>0).float(),binary) or not torch.equal((owner._binarize(cue)>0).float(),raw.flatten()):
        raise RuntimeError("Native actual raw and terminal discrepancy")
    if s["mode"]=="capture":out=binary;selected=np.zeros_like(candidate)
    else:
        rule=s["rule"];selected=candidate&(rule.score(X)>rule.threshold) if rule.enabled else np.zeros_like(candidate)
        out=torch.logical_xor(raw>0,torch.from_numpy(selected)).float()
    s["rows"].append(dict(tick=owner.tick_n,load=float(owner.n_stored/owner.cfg.n_ca3),cue=capture[0].flatten().tolist(),
        raw_bits=raw.flatten().int().tolist(),actual_terminal_bits=binary.flatten().int().tolist(),actual_out_bits=out.flatten().int().tolist(),
        candidate=np.flatnonzero(candidate[0]).tolist(),selected=np.flatnonzero(selected[0]).tolist(),
        trajectory_shape=list(trace.shape),trajectory_fp32_base64=base64.b64encode(trace.numpy().astype("<f4",copy=False).tobytes()).decode("ascii"),
        source_sha256=data_sha256(capture[0]),output_sha256=data_sha256(out)))
    s["pending"]=None
    return out
