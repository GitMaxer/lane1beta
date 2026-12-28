"""Soft local historical correction with explicit observed new-logit trust bound.
A dual ridge solve in observed event span, not a physical learning event.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class SoftReplayPolicy:
    max_new_drift:float=.05
    ridge:float=.15
    radius:float=1.
    def __post_init__(self):
        if (type(self.max_new_drift) not in (int,float) or not math.isfinite(self.max_new_drift)
            or not 1e-4<=self.max_new_drift<=.5 or type(self.ridge) not in (int,float)
            or not math.isfinite(self.ridge) or not .001<=self.ridge<=10
            or type(self.radius) not in (int,float) or not math.isfinite(self.radius) or not 0<self.radius<=4):
            raise ValueError("Bounded observed new-logit drift policy")


def soft_proposal(W,old,targets,new,policy):
    if (type(policy) is not SoftReplayPolicy or W.device.type!="cpu" or W.dtype!=torch.float32 or W.ndim!=2 or W.shape[1]<2
        or old.ndim!=2 or new.ndim!=2 or old.shape[1]!=W.shape[0] or new.shape[1]!=W.shape[0]
        or targets.shape!=(len(old),) or not 1<=len(old)<=128 or not 1<=len(new)<=256 or W.numel()>1_000_000
        or old.device.type!="cpu" or new.device.type!="cpu" or targets.device.type!="cpu"
        or old.dtype!=torch.float32 or new.dtype!=torch.float32 or targets.dtype!=torch.long
        or not bool(torch.isfinite(W).all() and torch.isfinite(old).all() and torch.isfinite(new).all())
        or bool(((targets<0)|(targets>=W.shape[1])).any())):
        raise ValueError("Bounded observed local replay geometry")
    O=old.double();N=new.double();base=W.double()
    E=-torch.softmax(O@base,dim=1);E[torch.arange(len(O)),targets]+=1.
    GOO=O@O.T;GON=O@N.T;GNN=N@N.T
    iO=torch.eye(len(O),dtype=torch.float64);iN=torch.eye(len(N),dtype=torch.float64)
    new_logits=new@W
    top=new_logits.topk(2,dim=-1).values
    margins=top[:,0]-top[:,1]
    expected_winner=new_logits.argmax(-1)
    def candidate(mu):
        if mu==0.:
            D=O.T@torch.linalg.solve(GOO+policy.ridge*iO,E)
        else:
            root=math.sqrt(mu)
            H=torch.cat((torch.cat((GOO+policy.ridge*iO,GON*root),dim=1),
                         torch.cat((GON.T*root,GNN*mu+policy.ridge*iN),dim=1)),dim=0)
            Y=torch.cat((E,torch.zeros((len(N),W.shape[1]),dtype=torch.float64)))
            U=torch.linalg.solve(H,Y)
            D=O.T@U[:len(O)]+N.T@(U[len(O):]*root)
        norm=float(D.norm());scale=min(1.,policy.radius/max(norm,1e-12))
        P=(base+D*scale).float()
        new_after=new@P
        drift=new_after-new_logits
        maximum=float(drift.abs().max())
        if not math.isfinite(maximum) or not bool(torch.isfinite(P).all()):raise RuntimeError("Nonfinite local soft replay")
        certified=margins>2*maximum
        changed=new_after.argmax(-1)!=expected_winner
        if bool((certified&changed).any()):raise RuntimeError("Observed new winner certificate violated")
        return P,dict(mu=mu,raw_norm=norm,scale=scale,new_maximum=maximum,new_rms=float(drift.square().mean().sqrt()),
                      actual_norm=float((P.double()-base).norm()),new_margin_certified=int(certified.sum()),
                      new_winner_changes=int(changed.sum()),certified_winner_changes=int((certified&changed).sum()))
    # Fixed geometric schedule, choose first feasible, no assumption of
    # monotonic maximum-coordinate drift; only actual rounded candidate bound.
    trials=[]
    for mu in (0.,.01,.03,.1,.3,1.,3.,10.,30.,100.,300.,1e3,3e3,1e4,3e4,1e5):
        proposed,receipt=candidate(mu);trials.append(receipt)
        if receipt["new_maximum"]<=policy.max_new_drift and receipt["actual_norm"]<=policy.radius+1e-5:
            return proposed,dict(selected=receipt,trials=trials,limit=policy.max_new_drift,
                rows_old=len(O),rows_new=len(N),admitted=True)
    # Fail closed: no write if no rounded candidate satisfies bound.
    return W.clone(),dict(selected=None,trials=trials,limit=policy.max_new_drift,rows_old=len(O),rows_new=len(N),admitted=False)


def apply_soft_replay(core,*,policy,expected_bank_sha256,new_gate,anchor_sha256,source_sha256,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    from .cam_stepwise import _identity
    from .cam_projector_replay import _protected,_losses,_SCOPE as capture
    from .cam_replay_codec import resolve_event_bank
    from .cam_protected_replay import observed_new_matrix
    from .cam_mistake_projector import _SCOPE as mistake
    from .cam_meta_projector import _SCOPE as meta
    from .cam_axis_credit import _SCOPE as axis
    loop=core.spiking_language_loop;owner=getattr(loop,"cam_event_replay_bank",None)
    if (type(policy) is not SoftReplayPolicy or disposable is not True
        or any(x.get() is not None for x in (capture,mistake,meta,axis)) or _identity(core)!=anchor_sha256
        or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or getattr(loop,"decoder_axis",None) is not None or not loop.learning_enabled or not getattr(loop,"projector_updates_enabled",True)):
        raise ValueError("Exact idle disposed soft replay owner required")
    require_quiescent_prediction_credit(loop,"local observed trust-region historical replay")
    bank=resolve_event_bank(loop,source_sha256,owner,expected_bank_sha256)
    n=observed_new_matrix(loop,new_gate)
    old=torch.stack([r["feature"] for r in bank])
    targets=torch.tensor([loop.token_to_col[r["target"]] for r in bank],dtype=torch.long)
    protected=_protected(core);clock=int(core.chemistry.tick);updates=loop.total_updates
    W=loop.w_projector.detach().clone();before=_losses(loop,bank)[1]
    result,receipt=soft_proposal(W,old,targets,n,policy)
    if receipt["admitted"]:
        with torch.no_grad():loop.w_projector.copy_(result)
    after=_losses(loop,bank)[1]
    if (_protected(core)!=protected or int(core.chemistry.tick)!=clock or loop.total_updates!=updates
        or data_sha256(bank)!=expected_bank_sha256):raise RuntimeError("Soft local W write changed non-projector owner")
    return dict(mode="soft",policy=dict(max_new_drift=policy.max_new_drift,ridge=policy.ridge,radius=policy.radius),
        receipt=receipt,start=before,end=after,physical_ticks=0,actual_projector_atomic_writes=int(receipt["admitted"]),
        actual_native_learn_batch_updates=0,start_projector=W.tolist(),start_projector_sha256=data_sha256(W),
        end_projector_sha256=data_sha256(loop.w_projector),protected_exact=True,
        bank_sha256=expected_bank_sha256,new_features_sha256=data_sha256(n))
