"""Experimental, owner-scoped contextual modulation of the seven native branches.

No persistent owner field, token IDs, target scores, synthetic spikes or default
activation. Explicit activation only; ContextVar keeps nested callers isolated.
The profile is a proposal, never a fact/authorization. Local Ca thresholds are
shifted before native ignition and native nonlinearity. Chemistry, branch
voltages, plateau clocks, local credit and soma/mesh transitions remain native.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

CHANNELS=("D1:sensory_text","D2:sensory_vector","D3:role",
          "D4:relation","D5:provenance","D6:salience","D7:continuity")
_ACTIVE=ContextVar("hmce2_branch_binding",default=None)

@dataclass(frozen=True)
class BranchProfile:
    source_pin:str
    model_pin:str
    scores:tuple[float,...]
    known:tuple[bool,...]
    authority:bool=False
    def validate(self):
        for h in (self.source_pin,self.model_pin):
            if type(h) is not str or len(h)!=64 or any(c not in "0123456789abcdef" for c in h):
                raise ValueError("exact digest pin required")
        if type(self.scores) is not tuple or type(self.known) is not tuple or len(self.scores)!=7 or len(self.known)!=7 or self.authority is not False:
            raise ValueError("seven proposal channels, no authority")
        if any(type(s) not in (int,float) or not math.isfinite(s) or abs(s)>1 or type(k) is not bool or (not k and s!=0) for s,k in zip(self.scores,self.known)):
            raise ValueError("invalid bounded score or unknown mask")

class BranchBinding:
    """One occurrence, explicit exact tree owners, bounded nonpersistent shifts.

    D7 is withheld until a successful *preceding* native step of the same
    tree/occurrence. Its strength is bounded by the previous measured afferent
    amplitude, not by target availability, predictions or future events.
    """
    MODES=("stock","typed","sham","opposite")
    # fixed derangement, physical channel identity is scrambled in sham
    SHAM=(2,4,0,6,1,3,5)
    def __init__(self,owners,profile,*,mode,grant=False,max_mv=6.,only=None,record=True):
        if type(profile) is not BranchProfile:raise TypeError("exact profile")
        profile.validate()
        if type(owners) is not tuple or not owners or len({id(o) for o in owners})!=len(owners):
            raise ValueError("exact owner tuple")
        if any(getattr(o,"k",None)!=7 for o in owners):raise ValueError("seven physical branches required")
        if mode not in self.MODES or type(grant) is not bool or type(record) is not bool or type(max_mv) not in (float,int) or not math.isfinite(max_mv) or not 0<max_mv<=6:
            raise ValueError("bounded explicit branch experiment")
        if only is not None and (type(only) is not tuple or len(set(only))!=len(only) or any(type(i) is not int or not 0<=i<7 for i in only)):raise ValueError("channel ablation")
        self.owners=owners;self.profile=profile;self.mode=mode;self.grant=grant
        self.max_mv=float(max_mv);self.only=only;self.record=record
        self.trace={};self.receipts=[]
    def index(self,tree):
        return next((i for i,o in enumerate(self.owners) if o is tree),None)
    def shift(self,tree,raw):
        i=self.index(tree)
        if i is None:return None
        if raw.ndim!=2 or raw.shape[1]!=7 or not bool(torch.isfinite(raw).all()):raise ValueError("actual finite branch projection")
        if self.mode=="stock" or not self.grant:return None
        # Cannot shift an entirely silent afferent row. No additive current.
        scores=list(self.profile.scores)
        if self.only is not None:scores=[s if j in self.only else 0. for j,s in enumerate(scores)]
        scores[6]*=self.trace.get(i,0.)
        if self.mode=="sham":scores=[scores[j] for j in self.SHAM]
        if self.mode=="opposite":scores=[-s for s in scores]
        if not any(scores):return None
        shift=raw.new_tensor(scores).unsqueeze(0)*self.max_mv
        shift=shift.expand(raw.shape[0],-1)
        return torch.where(raw.abs().amax(dim=1,keepdim=True)>1e-8,shift,torch.zeros_like(shift))
    def observe(self,tree,raw,shift,voltage,on,drive,soma):
        i=self.index(tree)
        if i is None:return
        # The trace belongs only to an ephemeral bound occurrence, not the
        # checkpoint and never a long-term memory or invented Ca event.
        prior=self.trace.get(i,0.)
        self.trace[i]=min(1.,float(raw.detach().abs().mean())/.05)
        if self.record:
            vec=lambda x: [float(y) for y in x.detach().float().reshape(-1,7).mean(0).cpu()]
            self.receipts.append(dict(owner=i,source_pin=self.profile.source_pin,
                mode=self.mode,grant=self.grant,prior_trace=prior,next_trace=self.trace[i],
                raw=vec(raw),shift=vec(shift) if shift is not None else [0.]*7,
                voltage=vec(voltage),plateau=vec(on),drive=vec(drive),
                somatic_mean=float(soma.detach().float().mean())))
    @contextmanager
    def activate(self):
        token=_ACTIVE.set(self)
        try:yield self
        finally:_ACTIVE.reset(token)

def current_binding(tree):
    value=_ACTIVE.get()
    return value if value is not None and value.index(tree) is not None else None
