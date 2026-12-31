"""M389: source-current selective predictions, never factual admission.

FIT evidence remains authoritative for observed propositions. A separate CAL
group can estimate transfer to an unseen observer; it does not resolve a
conflict, add an observed edge, or authorize execution. For fixed FIT score
s, group maximum of wrong predicted signs is exchangeable under independent
CAL/future groups. Admitting only s > kth largest CAL maximum, with
k=floor(alpha*(n+1)), bounds marginal probability of any admitted wrong sign
in a new group by k/(n+1). This is not a per-person conditional guarantee.
Sources, grouping, and raw pins are externally supplied; no authentication.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import floor, sqrt, isfinite
from threading import RLock
from types import MappingProxyType
from .independent_evidence_owner import EvidencePacket, EvidenceReceipt, IndependentEvidenceOwner

def confidence(receipt, mode):
    p,n,m=map(len,(receipt.positive_groups,receipt.negative_groups,receipt.mixed_groups))
    if p==n:return 0,0.
    k=max(p,n);total=p+n+m
    if mode=='fraction':s=k/total
    elif mode=='margin':s=(k-min(p,n))/sqrt(total)
    elif mode=='wilson':
        # Mixed groups contribute to denominator but not majority support.
        z=1.96;f=k/total
        s=(f+z*z/(2*total)-z*sqrt(f*(1-f)/total+z*z/(4*total*total)))/(1+z*z/total)
    else:raise ValueError('fixed score mode')
    return (1 if p>n else -1),s

@dataclass(frozen=True)
class PredictiveReceipt:
    lease_pin:str
    evidence:object
    sign:int
    score:float
    admitted:bool
    execution_permitted:bool=False

class EvidencePredictiveLease:
    def __setattr__(self,name,value):
        if getattr(self,"_sealed",False):raise AttributeError("immutable predictive lease policy")
        object.__setattr__(self,name,value)
    def __delattr__(self,name):
        if getattr(self,"_sealed",False):raise AttributeError("immutable predictive lease policy")
        object.__delattr__(self,name)
    def __init__(self, owner, calibration, *, expected_owner, mode='wilson', alpha=.2):
        if type(owner)is not IndependentEvidenceOwner or mode not in ('fraction','margin','wilson') or not isinstance(alpha,(float,int)) or isinstance(alpha,bool) or not isfinite(alpha) or not 0<alpha<1:raise ValueError('fixed bounded predictive policy')
        self._lock=RLock();self.owner=owner;self._owner=expected_owner;self.mode=mode;self.alpha=float(alpha);self._retired=False
        with owner._lock,owner.typed._lock:
            if not owner._current(expected_owner):raise ValueError('current FIT owner required')
            fit_groups={p.group for p in owner._packets.values()};fit_raw={}
            for p in owner._packets.values():
                if p.raw_pin in fit_raw and fit_raw[p.raw_pin]!=p.group:raise ValueError('shared raw pin cannot certify independent groups')
                fit_raw[p.raw_pin]=p.group
            maxima={};seen=set();raw_groups={};self._cal={}
            for p in calibration:
                owner._validate(p)
                if p.group in fit_groups or p.source in owner._packets or p.source in owner._retired or p.source in seen or p.raw_pin in fit_raw:raise ValueError('FIT/CAL independence')
                if p.raw_pin in raw_groups and raw_groups[p.raw_pin]!=p.group:raise ValueError('shared raw pin cannot certify independent groups')
                raw_groups[p.raw_pin]=p.group;seen.add(p.source);self._cal[p.source]=p.digest();mx=maxima.setdefault(p.group,0.)
                for role,target,sign in p.claims:
                    r=owner.query(p.subject,role,target,expected_pin=expected_owner)
                    guess,score=confidence(r,mode)
                    if guess and guess!=sign:mx=max(mx,score)
                maxima[p.group]=mx
            if not maxima:raise ValueError('nonempty independent CAL')
            self.groups=len(maxima);self.k=floor(self.alpha*(self.groups+1))
            self.threshold=float('inf') if self.k==0 else sorted(maxima.values(),reverse=True)[self.k-1]
            self.bound=self.k/(self.groups+1)
            self._pin=sha256(repr(('selective-observer-sign-v1',expected_owner,mode,self.alpha,self.threshold,tuple(sorted(self._cal.items())),tuple(sorted(maxima.items())))).encode()).hexdigest()
            self._cal=MappingProxyType(self._cal);self._sealed=True
    def pin(self):return self._pin
    def current(self,pin):
        with self.owner._lock,self.owner.typed._lock,self._lock:
            return pin==self._pin and not self._retired and self.owner._current(self._owner)
    def withdraw_cal(self,source,*,expected_pin,expected_source):
        with self.owner._lock,self.owner.typed._lock,self._lock:
            if not self.current(expected_pin) or self._cal.get(source)!=expected_source or source not in self._cal:raise ValueError('current CAL source required')
            object.__setattr__(self,"_retired",True)
    def predict(self,subject,role,target,*,expected_pin):
        with self.owner._lock,self.owner.typed._lock,self._lock:
            if not self.current(expected_pin):return None
            r=self.owner.query(subject,role,target,expected_pin=self._owner)
            sign,s=confidence(r,self.mode)
            return PredictiveReceipt(expected_pin,r,sign,s,bool(sign and s>self.threshold))
    def verify(self,receipt,*,expected_pin):
        if type(receipt)is not PredictiveReceipt or type(receipt.evidence)is not EvidenceReceipt or receipt.execution_permitted is not False or type(receipt.admitted)is not bool or type(receipt.sign)is not int or type(receipt.score)is not float or receipt.lease_pin!=expected_pin:return False
        r=receipt.evidence
        return receipt==self.predict(r.subject,r.role,r.target,expected_pin=expected_pin)
