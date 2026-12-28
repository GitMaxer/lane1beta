"""Experimental local low-rank replay correction protected on actual new traces.

One explicit readout-only algebraic W write, not native physical replay or a
learn_batch event. Uses actual observed historical/new local features only.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class ProtectedReplayPolicy:
    mode:str="protected"
    ridge:float=.15
    radius:float=1.
    seed:int=17
    def __post_init__(self):
        if (self.mode not in ("raw","protected","sham") or type(self.ridge) not in (int,float)
            or not math.isfinite(self.ridge) or not .001<=self.ridge<=10
            or type(self.radius) not in (int,float) or not math.isfinite(self.radius) or not 0<self.radius<=4
            or type(self.seed) is not int or not 0<=self.seed<=2**32-1):
            raise ValueError("Bounded explicit local protected replay policy")


def observed_new_matrix(loop,gate):
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(gate) is not dict or gate.get("mode")!="observe" or not 1<=len(gate.get("rows",()))<=256
        or gate["end_projector_sha256"]!=data_sha256(loop.w_projector)
        or gate["end_sha256"]!=data_sha256(loop.cam_mistake_ledger)):
        raise ValueError("Exact current native new-wave observation ledger required")
    rows=[];prev=-1
    for r in gate["rows"]:
        x=torch.tensor(r["actual_read"],dtype=torch.float32)
        z=torch.tensor(r["actual_logits"],dtype=torch.float32)
        if (x.shape!=(loop.d_features,) or not bool(torch.isfinite(x).all()) or not bool(x.norm()>0)
            or z.shape!=(len(loop.token_ids),) or data_sha256(z)!=r["raw_logits_sha256"]
            or r["native_tick"]<=prev or r["target"] not in loop.token_to_col
            or loop.token_ids[r["target_col"]]!=r["target"]):
            raise ValueError("Invalid actual new-wave feature event")
        prev=r["native_tick"];rows.append(x)
    return torch.stack(rows)


def proposal(W,old,targets,new,policy):
    if (W.device.type!="cpu" or W.dtype!=torch.float32 or W.ndim!=2 or old.ndim!=2 or new.ndim!=2
        or old.shape[1]!=W.shape[0] or new.shape[1]!=W.shape[0] or targets.shape!=(len(old),)
        or not 1<=len(old)<=128 or not 1<=len(new)<=256 or W.numel()>1_000_000
        or old.device.type!="cpu" or new.device.type!="cpu" or targets.device.type!="cpu"
        or old.dtype!=torch.float32 or new.dtype!=torch.float32 or targets.dtype!=torch.long
        or not bool(torch.isfinite(W).all() and torch.isfinite(old).all() and torch.isfinite(new).all())
        or bool(((targets<0)|(targets>=W.shape[1])).any()) or type(policy) is not ProtectedReplayPolicy):
        raise ValueError("Bounded local dual Gram geometry required")
    o=old.double();n=new.double()
    _,s,Vh=torch.linalg.svd(n,full_matrices=False)
    rank=int((s>max(1e-10,float(s.max())*1e-7)).sum())
    Q=Vh[:rank].T.contiguous()
    if policy.mode=="protected":basis=Q
    elif policy.mode=="sham":
        generator=torch.Generator().manual_seed(policy.seed)
        basis=torch.linalg.qr(torch.randn(W.shape[0],rank,generator=generator,dtype=torch.float64),mode="reduced").Q
    else:basis=Q[:,:0]
    Z=o-(o@basis)@basis.T if basis.numel() else o
    logits=o@W.double()
    p=torch.softmax(logits,dim=-1)
    E=-p;E[torch.arange(len(o)),targets]+=1.
    H=Z@Z.T+policy.ridge*torch.eye(len(Z),dtype=torch.float64)
    D=Z.T@torch.linalg.solve(H,E)
    raw_norm=float(D.norm())
    if not math.isfinite(raw_norm):raise RuntimeError("Nonfinite local replay correction")
    scale=min(1.,policy.radius/max(raw_norm,1e-12))
    delta=D*scale
    Wnew=(W.double()+delta).float()
    if not bool(torch.isfinite(Wnew).all()):raise RuntimeError("Nonfinite rounded replay correction")
    actual=Wnew.double()-W.double()
    drift=(new@Wnew)-(new@W)
    l2=float(actual.norm());maximum=float(drift.abs().max())
    if l2>policy.radius+1e-5 or (policy.mode=="protected" and maximum>1e-5):
        raise RuntimeError("Rounded protected replay trust-region drift")
    return Wnew,dict(rank=rank,raw_norm=raw_norm,scale=scale,actual_norm=l2,
        old_null_fraction=float(Z.norm()/o.norm()),protected_new_max_logit_drift=maximum,
        protected_new_rms_logit_drift=float(drift.square().mean().sqrt()),
        old_span_rows=len(old),new_span_rows=len(new))


def apply_protected_replay(core,*,policy,expected_bank_sha256,new_gate,anchor_sha256,source_sha256,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from .cam_stepwise import _identity
    from .cam_projector_replay import _validate_bank,_protected,_losses,_SCOPE as capture
    from .cam_mistake_projector import _SCOPE as mistake
    from .cam_meta_projector import _SCOPE as meta
    from .cam_axis_credit import _SCOPE as axis
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;bank=getattr(loop,"cam_event_replay_bank",None)
    if (type(policy) is not ProtectedReplayPolicy or disposable is not True
        or any(x.get() is not None for x in (capture,mistake,meta,axis)) or _identity(core)!=anchor_sha256
        or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or getattr(loop,"decoder_axis",None) is not None or not loop.learning_enabled or not getattr(loop,"projector_updates_enabled",True)):
        raise ValueError("Exact idle disposed protected replay owner required")
    require_quiescent_prediction_credit(loop,"local protected historical replay")
    from .cam_replay_codec import resolve_event_bank
    bank=resolve_event_bank(loop,source_sha256,bank,expected_bank_sha256)
    n=observed_new_matrix(loop,new_gate)
    old=torch.stack([r["feature"] for r in bank])
    targets=torch.tensor([loop.token_to_col[r["target"]] for r in bank],dtype=torch.long)
    protected=_protected(core);clock=int(core.chemistry.tick);updates=loop.total_updates
    W=loop.w_projector.detach().clone();before=_losses(loop,bank)[1]
    result,receipt=proposal(W,old,targets,n,policy)
    with torch.no_grad():loop.w_projector.copy_(result)
    after=_losses(loop,bank)[1]
    if (_protected(core)!=protected or int(core.chemistry.tick)!=clock or loop.total_updates!=updates
        or data_sha256(bank)!=expected_bank_sha256):raise RuntimeError("Protected local W write changed non-projector owner")
    return dict(mode=policy.mode,policy={"mode":policy.mode,"ridge":policy.ridge,"radius":policy.radius,"seed":policy.seed},receipt=receipt,
        start=before,end=after,physical_ticks=0,actual_projector_atomic_writes=1,actual_native_learn_batch_updates=0,
        start_projector=W.tolist(),start_projector_sha256=data_sha256(W),end_projector_sha256=data_sha256(loop.w_projector),
        protected_exact=True,bank_sha256=expected_bank_sha256,new_features_sha256=data_sha256(n))
