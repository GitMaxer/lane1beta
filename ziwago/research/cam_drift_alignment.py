"""Low-rank residual alignment for source-pinned native historical features.

Actual paired calibration rows are collected on two exact native anchors.
The resulting transport is a derived vector, never a new physical event.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True,eq=False)
class DriftMap:
    X:torch.Tensor
    A:torch.Tensor
    max_rel:float
    ridge:float
    def transform(self,z):
        if (type(z) is not torch.Tensor or z.device.type!="cpu" or z.dtype!=torch.float32 or z.shape[-1]!=self.X.shape[1]
            or z.ndim not in (1,2) or not bool(torch.isfinite(z).all())):raise ValueError("Bounded native feature geometry")
        v=z.double();delta=(v@self.X.T)@self.A
        cap=self.max_rel*v.norm(dim=-1,keepdim=True)
        delta=delta*(cap/delta.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp(max=1.)
        return (v+delta).to(z.dtype)

def fit_drift_map(X,Y,*,ridge=.1,max_rel=.5):
    """Minimum ridge residual: A=(XX^T+lambda I)^-1 (Y-X)."""
    if (type(X) is not torch.Tensor or type(Y) is not torch.Tensor or X.shape!=Y.shape or X.ndim!=2
        or not 4<=X.shape[0]<=128 or not 4<=X.shape[1]<=8192 or X.dtype!=torch.float32 or Y.dtype!=torch.float32
        or X.device.type!="cpu" or Y.device.type!="cpu" or not bool(torch.isfinite(X).all() and torch.isfinite(Y).all())
        or not bool((X.norm(dim=1)>0).all() and (Y.norm(dim=1)>0).all())
        or not math.isfinite(ridge) or not 1e-5<=ridge<=100. or not math.isfinite(max_rel) or not .01<=max_rel<=1.):
        raise ValueError("Bounded finite paired target-free calibration")
    x=X.double();y=Y.double()
    scale=(x.square().sum()/x.shape[0]).clamp_min(1e-12)
    A=torch.linalg.solve(x@x.T+ridge*scale*torch.eye(len(x),dtype=torch.float64),y-x)
    if not bool(torch.isfinite(A).all()):raise RuntimeError("Alignment solve failed")
    return DriftMap(x.clone(),A,max_rel,ridge)

def geometry_error(X,Y):
    return float((X.double()-Y.double()).square().sum()/Y.double().square().sum().clamp_min(1e-30))

def _paired(before,after,group):
    from ziwago.organism.trainer_handoff import data_sha256
    if len(before)!=len(after) or not 4<=len(before)<=128:raise ValueError("Exact bounded paired native observation group")
    x=[];y=[];keys=set();dropped=0
    for b,a in zip(before,after,strict=True):
        if (b["key"]!=a["key"] or b["key"] in keys or b["group"]!=group or a["group"]!=group
            or b["physical_ticks"]<=0 or a["physical_ticks"]<=0 or not b["native_dot_exact"] or not a["native_dot_exact"]):
            raise ValueError("Actual matched native source observation identity")
        keys.add(b["key"])
        if not b["eventful"] or not a["eventful"]:dropped+=1;continue
        for row,dest in ((b,x),(a,y)):
            t=torch.tensor(row["feature"],dtype=torch.float32)
            if data_sha256(t)!=row["decoder_input_sha256"]:raise ValueError("Actual native feature bytes differ")
            dest.append(t)
    if len(x)<4:raise ValueError("Insufficient paired native eventful rows")
    return torch.stack(x),torch.stack(y),keys,dropped

def calibrate_alignment(before,after,*,old_anchor,new_anchor,source_sha256):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(before) is not dict or type(after) is not dict:
        raise ValueError("Disjoint fit/dev source groups")
    if set(before)!= {"fit","dev"} or set(after)!={"fit","dev"}:raise ValueError("Both paired fit and dev groups required")
    for group in ("fit","dev"):
        for collection,anchor in ((before,old_anchor),(after,new_anchor)):
            if any(row["anchor_sha256"]!=anchor or row["source_sha256"]!=source_sha256 for row in collection[group]):
                raise ValueError("Native paired anchor/source mismatch")
    X,Y,fit_keys,fit_drop=_paired(before["fit"],after["fit"],"fit")
    U,V,dev_keys,dev_drop=_paired(before["dev"],after["dev"],"dev")
    if fit_keys&dev_keys or old_anchor==new_anchor:raise ValueError("Disjoint paired source groups and different native anchors")
    forward=fit_drift_map(X,Y);reverse=fit_drift_map(Y,X)
    dev0=geometry_error(U,V);devf=geometry_error(forward.transform(U),V)
    rev0=geometry_error(V,U);devr=geometry_error(reverse.transform(V),U)
    cycle=geometry_error(reverse.transform(forward.transform(U)),U)
    # Both directions must improve held-out geometry; budget is conservative.
    admitted=bool(devf<.98*dev0 and devr<.98*rev0 and cycle<dev0)
    report=dict(old_anchor=old_anchor,new_anchor=new_anchor,source_sha256=source_sha256,paired_sha256=data_sha256([before,after]),
        fit_count=len(X),dev_count=len(U),fit_dropped=fit_drop,dev_dropped=dev_drop,dev_identity=dev0,dev_aligned=devf,
        dev_reverse_identity=rev0,dev_reverse_aligned=devr,dev_cycle=cycle,admitted=admitted,
        forward_sha256=data_sha256([forward.X,forward.A]),reverse_sha256=data_sha256([reverse.X,reverse.A]),
        accounted_map_bytes=forward.X.numel()*8+forward.A.numel()*8)
    return forward,reverse,report

def apply_aligned_replay(core,*,before,after,old_anchor,anchor_sha256,source_sha256,bank_sha256,indices,mode,disposable=False):
    """Same fixed historical events; only derived current-coordinate input differs."""
    from .cam_stepwise import _identity
    from .cam_projector_replay import _protected
    from .cam_replay_codec import resolve_event_bank
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (mode not in ("raw","aligned_gate","aligned_diagnostic") or disposable is not True or _identity(core)!=anchor_sha256
        or source_sha256!=runtime_source_sha256() or core.life.training_active or core._evaluation_depth or not loop.learning_enabled
        or loop.mode!="normal" or getattr(loop,"decoder_axis",None) is not None
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or not getattr(loop,"projector_updates_enabled",True) or loop.w_projector.device.type!="cpu"):
        raise ValueError("Exact bounded disposable source readout replay")
    require_quiescent_prediction_credit(loop,"paired drift readout replay")
    bank=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,bank_sha256)
    if (type(indices) is not tuple or not 1<=len(indices)<=64 or any(type(i) is not int or not 0<=i<len(bank) for i in indices)
        or len(set(indices))!=len(indices) or bank[-1]["tick_ids"][-1]>int(core.chemistry.tick)):
        raise ValueError("Exact unique actual historical source indices")
    forward,reverse,cal=calibrate_alignment(before,after,old_anchor=old_anchor,new_anchor=anchor_sha256,source_sha256=source_sha256)
    protected=_protected(core);clock=int(core.chemistry.tick);updates=loop.total_updates;W=loop.w_projector.detach().clone()
    rows=[]
    if mode!="aligned_gate" or cal["admitted"]:
        for i in indices:
            e=bank[i];derived=mode!="raw";v=forward.transform(e["feature"]) if derived else e["feature"]
            if not bool(torch.isfinite(v).all()) or not bool(v.norm()>0):raise RuntimeError("Alignment feature invalid")
            result=loop.learn_batch(v.unsqueeze(0),[e["target"]],token_ids=list(loop.token_ids),task_modulation=1.)
            rr=result["per_position"][0]
            if result["updated"]!=1 or rr["mesh_credit_event_ticks"]!=0 or int(core.chemistry.tick)!=clock:
                raise RuntimeError("Derived native readout-only write advanced unrelated time")
            rows.append(dict(index=i,target=e["target"],source_ticks=e["tick_ids"],source_feature_sha256=e["feature_sha256"],
                used_feature_sha256=data_sha256(v),derived=derived,relative_displacement=float((v-e["feature"]).norm()/e["feature"].norm()),
                actual_native_loss=rr["loss"],applied_norm=rr["readout_applied_delta_norm"],after_W_sha256=data_sha256(loop.w_projector),
                physical_ticks=0,mesh_credit_event_ticks=0))
    if _protected(core)!=protected or loop.total_updates-updates!=len(rows) or data_sha256(bank)!=bank_sha256:
        raise RuntimeError("Derived source replay changed protected native state")
    return dict(mode=mode,calibration=cal,rows=rows,start_W=W.tolist(),end_W_sha256=data_sha256(loop.w_projector),physical_ticks=0,
        actual_projector_updates=len(rows),protected_exact=True,bank_sha256=bank_sha256)
