"""Conservative role-scope frame factorization from paired observed anchors.

A lexical anchor alone has no authority: it must occur in a source-supported
ordered local context. Frames retain all numerical context positions except
one independently varied slot (anti-unification), and only observed anchors
can use that frame. No hard-coded grammatical positions or token IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import combinations
from .scope_contrast import ContrastPair,ContrastRouter,_point,fit_contrast
from .scope_microfield import ScopeCandidate

@dataclass(frozen=True)
class TypedFrame:
    scope:str
    anchor_index:int
    pattern:tuple
    anchors:tuple
    support:tuple

@dataclass(frozen=True)
class FrameRouter:
    lexical:ContrastRouter
    frames:tuple
    def __post_init__(self):
        if type(self.lexical) is not ContrastRouter or type(self.frames) is not tuple or len(self.frames)>8192:
            raise ValueError("immutable frame owner")
        positives={(s,p) for s,p,g,b in self.lexical.anchors if g and not b}
        for f in self.frames:
            if type(f) is not TypedFrame or type(f.scope) is not str or not f.scope or type(f.pattern) is not tuple                     or type(f.anchor_index) is not int or not 0<=f.anchor_index<len(f.pattern)<=128:
                raise ValueError("bounded typed frame")
            if f.pattern[f.anchor_index] is not None or not 1<=f.pattern.count(None)<=2:
                raise ValueError("one anchor and at most one variable field")
            for p in f.pattern:
                if p is not None:_point(p)
            if type(f.anchors) is not tuple or f.anchors!=tuple(sorted(set(f.anchors))) or not f.anchors or any((f.scope,p) not in positives for p in f.anchors):
                raise ValueError("frame anchor qualification")
            if type(f.support) is not tuple or f.support!=tuple(sorted(set(f.support))) or not set(f.support)<=set(self.lexical.groups):
                raise ValueError("frame independent support")
    def read(self,tokens):
        x=tuple(_point(p) for p in tokens)
        prior=self.lexical.read(x)
        if prior.context is None:return prior
        for f in self.frames:
            if f.scope!=prior.context or len(x)!=len(f.pattern) or x[f.anchor_index] not in f.anchors:continue
            if all(p is None or i==f.anchor_index or p==x[i] for i,p in enumerate(f.pattern)):
                return ScopeCandidate("candidate",f.scope,0.,None)
        return ScopeCandidate("unknown",None,None,None)
    def digest(self):
        rows=[(f.scope,f.anchor_index,f.pattern,f.anchors,f.support) for f in self.frames]
        return sha256(json.dumps((self.lexical.digest(),rows),separators=(",",":"),allow_nan=False).encode()).hexdigest()

def fit_frames(pairs,*,minimum=2):
    pairs=tuple(pairs);lexical=fit_contrast(pairs,minimum=minimum)
    known={}
    for s,p,g,b in lexical.anchors:
        if g and not b:known.setdefault(s,set()).add(p)
    # Exact template positions, multiple independent declared observations.
    inventory={}
    for pair in pairs:
        if type(pair) is not ContrastPair:raise ValueError("qualified pair")
        points=known.get(pair.scope,set())
        idx=[i for i,p in enumerate(pair.positive) if p in points]
        if len(idx)!=1:continue
        i=idx[0];anchor=pair.positive[i]
        key=(pair.scope,i,pair.positive)
        inventory.setdefault(key,set()).add(pair.group)
    exact=[];templates=[]
    for (scope,i,seq),groups in inventory.items():
        if len(groups)<minimum:continue
        p=list(seq);p[i]=None
        f=TypedFrame(scope,i,tuple(p),(seq[i],),tuple(sorted(groups)))
        exact.append(f);templates.append((f,seq))
    # One wildcard local field only with distinct anchored contexts and
    # actual differing non-anchor observations. Full order is preserved.
    merged={}
    for (a,x),(b,y) in combinations(templates,2):
        if a.scope!=b.scope or a.anchor_index!=b.anchor_index or len(x)!=len(y) or a.anchors==b.anchors:continue
        i=a.anchor_index
        diff=[j for j,(p,q) in enumerate(zip(x,y)) if p!=q and j!=i]
        if len(diff)!=1:continue
        j=diff[0];pat=list(x);pat[i]=pat[j]=None
        key=(a.scope,i,tuple(pat));r=merged.setdefault(key,[set(),set()])
        r[0].update(a.anchors+b.anchors);r[1].update(a.support+b.support)
    frames=exact+[TypedFrame(s,i,p,tuple(sorted(v[0])),tuple(sorted(v[1]))) for (s,i,p),v in merged.items()]
    return FrameRouter(lexical,tuple(sorted(frames,key=lambda f:json.dumps((f.scope,f.anchor_index,f.pattern,f.anchors),separators=(",",":")))))
