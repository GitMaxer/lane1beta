"""Bounded time-addressed factors for witnessed singleton native increments.

No default write, no new eligibility or reward law. The native singleton
homosynaptic coincidence has a masked outer product form; factors are
captured before the native writer and checked against its actual state
afterwards. Query requires exact caller-observed local tick and current
mask. Missing/evicted events abstain, never infer a causal reward time.
"""
from __future__ import annotations
from itertools import combinations
import hashlib
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256


def witness_singleton(pre,error,post,z_pre,theta_m,*,ach,sleep_phase=False):
    """Derive factors at the native FP32 external-clock learn boundary."""
    if (not all(isinstance(t,torch.Tensor) and t.dtype==torch.float32 and t.device.type=="cpu"
                and torch.isfinite(t).all() for t in (pre,error,post,z_pre))
            or pre.ndim!=2 or len(pre)!=1 or error.ndim!=2 or len(error)!=1
            or error.shape!=post.shape or z_pre.shape!=(pre.shape[1],)
            or type(ach) not in (int,float) or not math.isfinite(ach) or not 0<=ach<=1
            or type(sleep_phase) is not bool):
        raise ValueError("bounded native FP32 singleton event required")
    if type(theta_m) not in (int,float) or not math.isfinite(theta_m):
        raise ValueError("finite native BCM threshold required")
    left=(error*torch.where(post>theta_m,1.,.5)).flatten()
    right=(.6*pre+.4*z_pre[None]).flatten()
    alpha=(.15 if sleep_phase else 1.)*(.5+.5*ach)
    return left,right,alpha


def reconstruct(left,right,alpha,mask):
    if (left.ndim!=1 or right.ndim!=1 or mask.shape!=(left.numel(),right.numel())
            or mask.dtype!=torch.bool or left.dtype!=torch.float32 or right.dtype!=torch.float32
            or left.device.type!="cpu" or right.device.type!="cpu" or mask.device.type!="cpu"
            or not torch.isfinite(left).all() or not torch.isfinite(right).all()
            or type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1):
        raise ValueError("invalid bounded factor or contact mask")
    hom=(left[:,None]@right[None,:])*mask
    result=torch.zeros_like(hom).add_(hom,alpha=alpha)
    if not torch.isfinite(result).all():raise ValueError("factor reconstruction overflow")
    return result


class FactorCreditLog:
    """Fixed-capacity FP32 two-vector log with int32 time address.

    Mask is owned by native receiver and not duplicated; this log binds
    its 32-byte digest and validates it on every write/read. The sole
    mutable time cursor is int32. Last-event horizon and true reward
    identity are not available when choosing retention.
    """
    def __init__(self,mask,*,capacity=3,policy="recent"):
        if (not isinstance(mask,torch.Tensor) or mask.ndim!=2 or mask.dtype!=torch.bool
                or mask.device.type!="cpu" or min(mask.shape)<1 or max(mask.shape)>256
                or type(capacity) is not int or not 1<=capacity<=8
                or policy not in ("recent","first","spread","hash")):
            raise ValueError("invalid bounded factor log geometry")
        self._mask_hash=bytes.fromhex(data_sha256(mask))
        self.shape=tuple(mask.shape);self.capacity=capacity;self.policy=policy
        self.left=torch.zeros(capacity,mask.shape[0],dtype=torch.float32)
        self.right=torch.zeros(capacity,mask.shape[1],dtype=torch.float32)
        self.alpha=torch.zeros(capacity,dtype=torch.float32)
        self.ticks=torch.zeros(capacity,dtype=torch.int32)
        self.last_tick=torch.zeros((),dtype=torch.int32)

    def validate_mask(self,mask):
        if (not isinstance(mask,torch.Tensor) or mask.shape!=self.shape or mask.dtype!=torch.bool
                or mask.device.type!="cpu" or bytes.fromhex(data_sha256(mask))!=self._mask_hash):
            raise ValueError("changed native contact mask")

    @torch.no_grad()
    def observe(self,tick,left,right,alpha,mask):
        self.validate_mask(mask)
        if type(tick) is not int or not int(self.last_tick)<tick<=2**31-1:
            raise ValueError("strict monotonic int32 local clock required")
        reconstruct(left,right,alpha,mask)  # admit before mutation
        slots=[i for i,t in enumerate(self.ticks.tolist()) if t>0]
        if len(slots)<self.capacity:dest=next(i for i in range(self.capacity) if i not in slots)
        elif self.policy=="first":dest=None
        elif self.policy=="recent":dest=min(slots,key=lambda i:int(self.ticks[i]))
        else:
            candidates=[(int(self.ticks[i]),i) for i in slots]+[(tick,None)]
            if self.policy=="hash":
                # Deterministic target-independent priority, no RNG state
                # or implicit list of previous events.
                selected=sorted(candidates,key=lambda x:hashlib.sha256(str(x[0]).encode()).digest())[:self.capacity]
            else:
                def score(rows):
                    tt=sorted(t for t,_ in rows)
                    return (tt[-1]-tt[0],min((b-a for a,b in zip(tt,tt[1:])),default=0),tuple(tt))
                selected=max(combinations(candidates,self.capacity),key=score)
            if (tick,None) not in selected:dest=None
            else:dest=next(i for t,i in candidates[:-1] if (t,i) not in selected)
        if dest is not None:
            self.left[dest].copy_(left);self.right[dest].copy_(right)
            self.alpha[dest]=alpha;self.ticks[dest]=tick
        self.last_tick.fill_(tick)
        return dest is not None

    @torch.no_grad()
    def query(self,tick,mask):
        self.validate_mask(mask)
        if type(tick) is not int or not 1<=tick<=int(self.last_tick):
            raise ValueError("query must address a past observed-clock time")
        ids=torch.where(self.ticks==tick)[0]
        if not len(ids):return None
        if len(ids)!=1:raise RuntimeError("contested time address")
        i=int(ids[0]);return reconstruct(self.left[i],self.right[i],float(self.alpha[i]),mask)

    def byte_count(self):
        return sum(t.numel()*t.element_size() for t in (self.left,self.right,self.alpha,self.ticks,self.last_tick))+len(self._mask_hash)
