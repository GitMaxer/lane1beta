"""Source-paired local predicate contrast anchors, detached candidate-only.

Unchanged numeric tokens in a positive/negative source pair provide no
evidence for the scope. Only the aligned difference components can earn a
typed anchor. Repeated support counts independently declared source groups,
not occurrences, and competing positive/negative evidence vetoes an anchor.
No token IDs, labels, or target scope are supplied at read.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .scope_microfield import ScopeCandidate,_unit

def span(tokens,spans):
    v=np.asarray(tokens)
    if v.dtype.kind not in 'iuf':raise ValueError('real numeric token views')
    v=v.astype(np.float64,copy=False)
    if v.ndim!=2 or v.shape[1]!=64 or not 3<=len(v)<=128 or not np.isfinite(v).all() or np.max(abs(v))>1e6:
        raise ValueError("bounded 64D token views")
    k=tuple(tuple(s) for s in spans)
    if len(k)!=2 or any(len(s)!=2 or any(type(i) is not int for i in s) or not 0<=s[0]<s[1]<=len(v) for s in k):
        raise ValueError("observed mention spans")
    if k[0][1]>=k[1][0]:raise ValueError("predicate span required")
    return tuple(tuple(map(float,_unit(x))) for x in v[k[0][1]:k[1][0]])

def _pin(x):
    if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError("raw source digest")
    return x

def _point(x):
    if type(x) is not tuple or len(x)!=64 or np.asarray(x).dtype.kind not in 'iuf' or not np.isfinite(x).all() or abs(np.linalg.norm(x)-1)>1e-8:
        raise ValueError("unit 64D anchor")
    return x

@dataclass(frozen=True)
class ContrastPair:
    group:str
    scope:str
    positive_sha:str
    negative_sha:str
    positive:tuple
    negative:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group or type(self.scope) is not str or not self.scope:
            raise ValueError("declared group and scope")
        if _pin(self.positive_sha)==_pin(self.negative_sha):raise ValueError("distinct raw sources")
        if any(type(s) is not tuple or not 1<=len(s)<=128 for s in (self.positive,self.negative)):
            raise ValueError("bounded paired lexical spans")
        for p in self.positive+self.negative:_point(p)

@dataclass(frozen=True)
class ContrastRouter:
    anchors:tuple
    groups:tuple
    sources:tuple
    radius:float
    def __post_init__(self):
        if type(self.anchors) is not tuple or len(self.anchors)>8192 or type(self.radius) is not float or not 0<=self.radius<=1e-6:
            raise ValueError("bounded immutable anchor model")
        keys=set()
        for row in self.anchors:
            if type(row) is not tuple or len(row)!=4:raise ValueError("anchor row")
            s,p,g,b=row
            if type(s) is not str or not s or type(g) is not int or type(b) is not int or min(g,b)<0 or not g+b or bool(g) and bool(b):
                raise ValueError("typed independent support")
            _point(p)
            if (s,p) in keys:raise ValueError("duplicate typed point")
            keys.add((s,p))
        for seq in (self.groups,self.sources):
            if type(seq) is not tuple or seq!=tuple(sorted(set(seq))) or any(type(x) is not str or not x for x in seq):
                raise ValueError("canonical source inventory")
        if len(self.sources)!=2*len(self.groups):raise ValueError("paired evidence inventory")
        for p in self.sources:_pin(p)
    def read(self,tokens):
        if type(tokens) not in (tuple,list) or not 1<=len(tokens)<=128:raise ValueError('bounded predicate span')
        x=np.stack([_point(p) for p in tokens])
        winners={}
        for scope,p,positive,negative in self.anchors:
            best=max(0.,float(1-np.max(x@p)))
            if best<=self.radius:
                a,b=winners.get(scope,(0,0))
                winners[scope]=(a+positive,b+negative)
        # One conflicting component is enough to veto a local candidate.
        admitted=[k for k,(good,bad) in winners.items() if good and not bad]
        if len(admitted)!=1:return ScopeCandidate("unknown",None,None,None)
        return ScopeCandidate("candidate",admitted[0],None,None)
    def digest(self):
        return sha256(json.dumps((self.anchors,self.groups,self.sources,self.radius),separators=(",",":"),allow_nan=False).encode()).hexdigest()

def fit_contrast(pairs,*,minimum=2,radius=1e-8):
    pairs=tuple(pairs)
    if not 2<=len(pairs)<=4096 or any(type(p) is not ContrastPair for p in pairs):
        raise ValueError("bounded paired evidence")
    if type(minimum) is not int or not 2<=minimum<=64 or type(radius) is not float or not 0<=radius<=1e-6:
        raise ValueError("conservative local anchor policy")
    groups={p.group for p in pairs};sources={s for p in pairs for s in (p.positive_sha,p.negative_sha)}
    if len(groups)!=len(pairs) or len(sources)!=2*len(pairs):raise ValueError("independent sources/groups")
    # Set difference intentionally ignores rearrangements of identical
    # lexical content: this learner is a typed local anchor, not syntax.
    evidence={}
    for p in pairs:
        pos,neg=set(p.positive),set(p.negative)
        for side,points in enumerate((pos-neg,neg-pos)):
            for point in points:
                row=evidence.setdefault((p.scope,point),[0,0])
                row[side]+=1
    anchors=[]
    for (scope,point),(good,bad) in sorted(evidence.items()):
        if good>=minimum and not bad:anchors.append((scope,point,good,0))
        elif bad>=minimum and not good:anchors.append((scope,point,0,bad))
        elif good and bad:anchors.append((scope,point,0,bad))
    return ContrastRouter(tuple(anchors),tuple(sorted(groups)),tuple(sorted(sources)),radius)
