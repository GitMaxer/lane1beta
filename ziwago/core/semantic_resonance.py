"""Opt-in bounded pre-MESH resonance; no token IDs, scores, or persistent writes.

Exact owner identity and occurrence pin required. The actual native state is
nonzero before a proposal can act. Existing native transport, physical event
admission and credit gates remain the exclusive owners of spikes/learning.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch
import torch.nn.functional as F

_ACTIVE=ContextVar('hmce2_semantic_resonance',default=None)

class ResonanceBinding:
    def __init__(self,owner,*,occurrence,model,hint,mode='typed',grant=False,gain=.2):
        if not all(type(p) is str and len(p)==64 and all(c in '0123456789abcdef' for c in p) for p in (occurrence,model)):raise ValueError('exact occurrence/model pins')
        if mode not in ('typed','sham','stock') or type(grant) is not bool or type(gain) not in (int,float) or not math.isfinite(gain) or not 0<=gain<=.25:raise ValueError('bounded explicit policy')
        if hint is not None:
            if not isinstance(hint,torch.Tensor) or hint.shape!=(64,) or not bool(torch.isfinite(hint).all()) or float(hint.norm())<=1e-8:raise ValueError('finite nonzero native 64D cue')
            hint=F.normalize(hint.detach().float().clone(),dim=0)
        self.owner=owner;self.occurrence=occurrence;self.model=model;self.hint=hint;self.mode=mode;self.grant=grant;self.gain=float(gain);self.audit=[]
    @contextmanager
    def activate(self):
        tok=_ACTIVE.set(self)
        try:yield self
        finally:_ACTIVE.reset(tok)
    def apply(self,state):
        if state.shape!=(64,) or not bool(torch.isfinite(state).all()):raise ValueError('actual native 64D state')
        status='stock' if self.mode=='stock' else 'no_grant' if not self.grant else 'no_evidence' if self.hint is None else 'silent' if float(state.norm())<=1e-8 else 'applied'
        out=state
        if status=='applied':
            hint=self.hint.to(state)
            # Equal-norm, fixed permutation sham; no target or output token access.
            if self.mode=='sham':hint=torch.roll(hint,17)
            out=F.normalize(state+self.gain*hint,p=2,dim=0)
        self.audit.append(dict(status=status,mode=self.mode,delta=float((out-state).norm()),native_norm=float(state.norm()),output_norm=float(out.norm())))
        return out

def apply_resonance(owner,state):
    x=_ACTIVE.get()
    return state if x is None or x.owner is not owner else x.apply(state)
