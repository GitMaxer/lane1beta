"""Endogenous arrival-order ledger: identity hypotheses, no supplied time label."""
from collections import Counter
import numpy as np
from .geometry import unit

class ArrivalLedger:
    def __init__(self):self.frame=-1;self.addresses={};self.unknown=0
    def advance(self,identities):
        self.frame+=1
        for key in identities:
            if key is None:self.unknown+=1;continue
            self.addresses.setdefault(key,[]).append(self.frame)
    def relation(self,event,anchor):
        if event==anchor:raise ValueError('distinct addresses')
        a=self.addresses.get(event,[]);b=self.addresses.get(anchor,[])
        if len(a)>1 or len(b)>1:return 'ambiguous',None
        if not a or not b:return 'missing',None
        return 'arrival_order',1+int(np.sign(a[0]-b[0]))

class Identity:
    def __init__(self,fit,cal):
        keys=sorted({k for k,x in fit});self.keys=keys
        self.mu=np.stack([unit(np.mean([x for k,x in fit if k==j],axis=0)) for j in keys])
        readings=[(self.raw(x),k) for k,x in cal];best=None
        good=[(s,m) for (j,s,m),k in readings if j==k and m>1e-9]
        for s,_ in good:
            for _,m in good:
                taken=[(j,k) for (j,a,b),k in readings if a>=s-1e-12 and b>=m-1e-12]
                if not taken or any(j!=k for j,k in taken):continue
                v=(len(taken),m,s)
                if best is None or v>best:best=v
        self.threshold=None if best is None else (best[2]-1e-12,best[1]-1e-12)
        self.calibrated=0 if best is None else best[0]
    def raw(self,x):
        p=self.mu@unit(x);ix=np.argsort(p);return self.keys[ix[-1]],float(p[ix[-1]]),float(p[ix[-1]]-p[ix[-2]])
    def read(self,x):
        j,s,m=self.raw(x)
        return j if self.threshold is not None and s>=self.threshold[0] and m>=self.threshold[1] else None
