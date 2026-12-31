"""Candidate-only local predicate scope microfield, detached from native execution.

64D role-bound superposition of the actual numeric context between observed
mentions. Scope values are learned from externally typed training examples;
classification never converts an inferred context into an observed receipt.
A calibrated geometric gate may refuse every class. No token ID in the model.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np

MODES=("binding","bag","last","recode","reverse","shuffled","length")

def _unit(a):
    a=np.asarray(a)
    if a.dtype.kind not in "iuf":raise ValueError("real numeric feature")
    a=a.astype(np.float64,copy=False)
    d=np.linalg.norm(a)
    if not np.isfinite(d) or d<=1e-12:raise ValueError("nonzero finite feature")
    return a/d

def feature(tokens,spans,mode="binding"):
    v=np.asarray(tokens)
    if v.dtype.kind not in "iuf":raise ValueError("real numeric token views")
    v=v.astype(np.float64,copy=False)
    if v.ndim!=2 or v.shape[1]!=64 or not 3<=len(v)<=128 or not np.isfinite(v).all() or np.max(abs(v))>1e6:
        raise ValueError("bounded source token views")
    k=tuple(tuple(s) for s in spans)
    if len(k)!=2 or any(len(s)!=2 or any(type(i) is not int for i in s) or not 0<=s[0]<s[1]<=len(v) for s in k):
        raise ValueError("observed mention spans")
    lo,hi=k[0][1],k[1][0]
    if not lo<hi:raise ValueError("ordered nonoverlapping spans and a predicate context")
    x=np.stack([_unit(row) for row in v[lo:hi]])
    if mode=="last":return _unit(x[-1])
    if mode=="length":return np.eye(64)[min(len(x),63)]
    if mode=="bag":return _unit(x.sum(0))
    if mode not in ("binding","recode","reverse","shuffled"):raise ValueError("known arm")
    if mode=="reverse":x=x[::-1]
    if mode=="shuffled":
        h=sha256(v.astype("<f8").tobytes()).digest()
        x=x[np.random.default_rng(int.from_bytes(h[:8],"little")).permutation(len(x))]
    # Position-bound superposition uses orthogonal signed circular permutations
    # rather than stacking a matrix of labels. First/last boundary is retained
    # by additional independently signed binding terms within the same 64D.
    signs=np.where(np.arange(64)%2==0,1.,-1.)
    z=sum(np.roll(row,((11*i+5)%64))*np.roll(signs,i) for i,row in enumerate(x))
    z+=.5*np.roll(x[0],17)+.5*np.roll(x[-1],37)
    z=_unit(z)
    return z[np.random.default_rng(20261230).permutation(64)] if mode=="recode" else z

@dataclass(frozen=True)
class ScopeExample:
    group:str
    source_sha:str
    scope:str|None
    point:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>256:
            raise ValueError("bounded independent group")
        if type(self.source_sha) is not str or len(self.source_sha)!=64 or any(c not in "0123456789abcdef" for c in self.source_sha):
            raise ValueError("source digest")
        if self.scope is not None and (type(self.scope) is not str or not self.scope):
            raise ValueError("external fit scope")
        if np.asarray(self.point).dtype.kind not in 'iuf':raise ValueError('real numeric feature')
        p=tuple(map(float,self.point))
        if len(p)!=64 or not np.isfinite(p).all() or abs(np.linalg.norm(p)-1)>1e-8:
            raise ValueError("unit 64D")
        object.__setattr__(self,"point",p)

@dataclass(frozen=True)
class ScopeCandidate:
    status:str
    context:str|None
    distance:float|None
    margin:float|None
    authority:str="inferred_candidate_only"
    execution_permitted:bool=False
    def __post_init__(self):
        if self.authority!="inferred_candidate_only" or self.execution_permitted is not False:
            raise ValueError("inferred candidate has no execution/source authority")
        if (self.status not in ("candidate","unknown") or
                (self.status=="candidate")!=(type(self.context) is str and bool(self.context)) or
                self.status=="unknown" and self.context is not None):
            raise ValueError("candidate context readiness")
        for v in (self.distance,self.margin):
            if v is not None and (type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=2):
                raise ValueError("bounded candidate metric")

@dataclass(frozen=True)
class ScopeRouter:
    prototypes:tuple
    source_groups:tuple
    source_pins:tuple
    radius:float|None
    margin:float|None
    mode:str="binding"
    def __post_init__(self):
        if self.mode not in MODES or type(self.prototypes) is not tuple or not 1<=len(self.prototypes)<=4096:
            raise ValueError("explicit feature schema and bounded immutable prototypes")
        for row in self.prototypes:
            if type(row) is not tuple or len(row)!=2 or type(row[0]) is not str or type(row[1]) is not tuple:
                raise ValueError("canonical typed prototype")
            p=np.asarray(row[1])
            if p.dtype.kind not in "iuf" or p.shape!=(64,) or not np.isfinite(p).all() or abs(np.linalg.norm(p)-1)>1e-8:
                raise ValueError("unit 64D prototype")
        if self.prototypes!=tuple(sorted(set(self.prototypes))):raise ValueError("canonical distinct prototypes")
        for seq in (self.source_groups,self.source_pins):
            if type(seq) is not tuple or any(type(x) is not str or not x for x in seq) or seq!=tuple(sorted(set(seq))):
                raise ValueError("canonical independent source inventory")
        if len(self.source_groups)!=len(self.source_pins) or any(len(x)!=64 or any(c not in "0123456789abcdef" for c in x) for x in self.source_pins):
            raise ValueError("source pin inventory")
        if (self.radius is None)!=(self.margin is None):raise ValueError("both calibration thresholds or neither")
        if self.radius is not None and (type(self.radius) is not float or type(self.margin) is not float
                 or not 0<=self.radius<=1 or not 0<self.margin<=2):raise ValueError("calibrated policy")
    def digest(self):
        return sha256(json.dumps(("scope.microfield.v1",self.mode,self.prototypes,self.source_groups,self.source_pins,self.radius,self.margin),separators=(",",":"),allow_nan=False).encode()).hexdigest()
    def read_tokens(self,tokens,spans):
        return self.read(feature(tokens,spans,self.mode))
    def raw(self,x):
        p=_unit(x)
        if p.shape!=(64,):raise ValueError("64D query")
        if not self.prototypes:return None,None,None
        # Class nearest geometry, not counts/votes. Exact equal positive source
        # rows collapse to one point; cross-class geometry ties are refused.
        best={}
        for scope,row in self.prototypes:
            d=max(0.,min(2.,float(1.-np.dot(p,row))))
            best[scope]=min(best.get(scope,2.),d)
        ranks=sorted((d,k) for k,d in best.items())
        if len(ranks)<2:return None,None,None
        a,ctx=ranks[0];b=ranks[1][0]
        if b-a<=1e-10:return None,a,b-a
        return ctx,a,b-a
    def read(self,x):
        ctx,d,m=self.raw(x)
        if (ctx in (None,"") or self.radius is None or d>self.radius or m<self.margin):
            return ScopeCandidate("unknown",None,d,m)
        return ScopeCandidate("candidate",ctx,d,m)

def fit_router(fit,cal,*,mode='binding'):
    fit,cal=tuple(fit),tuple(cal)
    records=fit+cal
    if not 4<=len(records)<=4096 or any(type(r) is not ScopeExample for r in records):
        raise ValueError("bounded numeric evidence")
    if len({r.source_sha for r in records})!=len(records) or len({r.group for r in records})!=len(records):
        raise ValueError("independent fit/cal groups and raw sources required")
    labels={r.scope for r in fit if r.scope is not None}
    if not 2<=len(labels)<=64 or labels!={r.scope for r in cal if r.scope is not None} or not any(r.scope is None for r in cal):
        raise ValueError("calibrated known/unknown scopes")
    # Unknown fit rows are contrast anchors, not candidate classes. Keep
    # them as a single refusal class in ranking, with a sentinel unavailable
    # as a user context label.
    if "" in labels:raise ValueError("reserved contrast")
    groups={}
    for r in fit:
        key=r.point
        groups.setdefault(key,set()).add(r.scope or "")
    prototypes=tuple(sorted((label,p) for p,ls in groups.items() for label in ls))
    base=ScopeRouter(prototypes,tuple(sorted(r.group for r in records)),tuple(sorted(r.source_sha for r in records)),None,None,mode)
    raw=[base.raw(r.point) for r in cal]
    feasible=[]
    # Fixed finite policy family; select only on independent calibration and
    # require zero wrong admissions and at least one correct per context.
    for radius in np.linspace(0,1,41):
        for margin in np.linspace(.025,.75,30):
            admitted=[(s,d,m,r) for (s,d,m),r in zip(raw,cal)
                      if s not in (None,"") and d<=radius and m>=margin]
            if admitted and all(r.scope==s for s,d,m,r in admitted) and {s for s,d,m,r in admitted}==labels:
                feasible.append((len(admitted),-float(radius),float(margin)))
    if not feasible:return base
    _,radius,margin=max(feasible)
    return ScopeRouter(prototypes,base.source_groups,base.source_pins,-radius,margin,mode)
