"""Detached HMCE2 Wave4 guard references, never native activation.

This reference narrows the ordinary finite FP32/FP64 proposal domain without
changing donor arithmetic on admitted inputs. Scope leases are synchronous,
owner/thread/task bound and revoked at context exit. An actual native writer
would need to check the lease immediately before each mutation. No generic
authorization, no source-identity or concurrent-writer guarantee.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import asyncio,threading
import torch

def strict_bounded_delta(delta,gains,support):
    if (type(delta)is not torch.Tensor or type(gains)is not torch.Tensor or type(support)is not torch.Tensor
            or delta.layout!=torch.strided or gains.layout!=torch.strided or support.layout!=torch.strided
            or delta.dtype not in (torch.float32,torch.float64)or gains.dtype!=delta.dtype or support.dtype!=torch.bool
            or delta.device!=gains.device or delta.device!=support.device or support.shape!=delta.shape
            or delta.numel()==0):
        raise ValueError("ordinary same-device FP32/64 proposal and exact Boolean support")
    try:fits=torch.broadcast_shapes(delta.shape,gains.shape)==delta.shape
    except RuntimeError as err:raise ValueError("invalid gain broadcast")from err
    if not fits:raise ValueError("gain broadcast changes proposal shape")
    if not bool(torch.isfinite(delta).all() and torch.isfinite(gains).all()):
        raise ValueError("finite proposal and gains")
    # Same donor expression and operation order (no reduction rewrite/cast).
    changed=delta*gains.to(delta).clamp(min=0.,max=1.5)*support.to(delta)
    n=changed.norm();d=delta.norm()
    if not bool(torch.isfinite(n) and torch.isfinite(d)):
        raise ValueError("finite represented norm")
    ratio=(d/n.clamp_min(1e-20)).clamp(max=1.)
    out=changed*ratio
    if not bool(torch.isfinite(out).all()):raise ValueError("finite represented output")
    return out

_ACTIVE=ContextVar("hmce2_reference_revocable_scope",default=None)
def _task():
    try:return asyncio.current_task()
    except RuntimeError:return None

class Lease:
    __slots__=("_policy","_owners","_thread","_async_task","_active","_suspended")
    def __init__(self,policy,owners):
        self._policy=policy;self._owners=owners;self._thread=threading.current_thread()
        self._async_task=_task();self._active=True;self._suspended=False
    def _same_lane(self):
        return self._thread is threading.current_thread() and self._async_task is _task()
    def permits(self,owner):
        return (self._active and not self._suspended and self._same_lane()
                and _ACTIVE.get()is self and any(o is owner for o in self._owners))
    def policy_for(self,owner):
        return self._policy if self.permits(owner)else None

@contextmanager
def activate_reference(policy,owners):
    if type(owners)is not tuple or not owners or len({id(o)for o in owners})!=len(owners):
        raise ValueError("exact distinct owner tuple")
    parent=_ACTIVE.get();same_parent=parent is not None and parent._same_lane()
    if same_parent and (not parent._active or parent._suspended):
        raise ValueError("stale or suspended scope cannot create a child")
    lease=Lease(policy,owners)
    if same_parent:parent._suspended=True
    token=_ACTIVE.set(lease)
    try:yield lease
    finally:
        lease._active=False
        _ACTIVE.reset(token)
        if same_parent:parent._suspended=False

def current_reference(owner):
    lease=_ACTIVE.get()
    return None if lease is None else lease.policy_for(owner)
