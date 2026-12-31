"""Source-qualified factorized charts on actual numeric Flat token views.

Exact numeric anchors deliberately refuse unseen lexical meanings. No
label/target identity supplied to inference. This is a typed candidate,
never factual authority.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json
import numpy as np
from ..hmce.vsa2_projector.scope_contrast import _point,_pin
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots


def pin(x):
    return sha256(json.dumps(x,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def point(x):
    v=np.asarray(x,float)
    if v.shape!=(64,) or not np.isfinite(v).all() or np.linalg.norm(v)<=1e-12:raise ValueError("64D viewed token")
    return tuple(map(float,v/np.linalg.norm(v)))

def segments(tokens,spans):
    v=np.asarray(tokens)
    if v.ndim!=2 or v.shape[1]!=64 or not 3<=len(v)<=128 or not np.isfinite(v).all():raise ValueError("bounded 64D source")
    if type(spans) is not tuple or len(spans)!=2 or any(type(s) is not tuple or len(s)!=2 or any(type(i) is not int for i in s) for s in spans):raise ValueError("typed observed spans")
    (a,b),(c,d)=spans
    if not 0<=a<b<c<d<=len(v):raise ValueError("ordered nonoverlapping spans with predicate")
    x=tuple(point(t) for t in v)
    return x[:a],x[b:c],x[d:]


@dataclass(frozen=True)
class Pair:
    group:str
    source_a:str
    source_b:str
    active:tuple
    passive:tuple
    active_actor:int
    passive_actor:int

    def __post_init__(self):
        _pin(self.source_a);_pin(self.source_b)
        if type(self.group) is not str or not self.group or len(self.group)>256 or self.source_a==self.source_b or self.active_actor!=0 or self.passive_actor!=1 or type(self.active_actor) is not int or type(self.passive_actor) is not int:
            raise ValueError("observed role pair required")
        if not self.active or not self.passive:raise ValueError("nonnull predicate")
        for p in self.active+self.passive:_point(p)


@dataclass(frozen=True)
class Rule:
    before:tuple
    after:tuple
    actor:int


@dataclass(frozen=True)
class Grammar:
    rules:tuple
    groups:tuple
    sources:tuple
    _seal:str=field(default="",init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.rules) is not tuple or not self.rules or type(self.groups) is not tuple or type(self.sources) is not tuple or len(self.sources)!=2*len(self.groups):
            raise ValueError("immutable paired grammar")
        if len(set(self.groups))!=len(self.groups) or len(set(self.sources))!=len(self.sources):
            raise ValueError("independent grammar witnesses")
        for r in self.rules:
            if type(r) is not Rule or type(r.actor) is not int or r.actor not in (0,1) or type(r.before) is not tuple or type(r.after) is not tuple:
                raise ValueError("typed wrapper")
            for p in r.before+r.after:_point(p)
        for p in self.sources:_pin(p)
    @property
    def digest(self):return pin((tuple((r.before,r.after,r.actor) for r in self.rules),self.groups,self.sources))
    @property
    def current(self):return self._seal==self.digest


def fit(pairs):
    seen=set();sources=set();evidence={}
    for p in pairs:
        if type(p) is not Pair or p.group in seen or p.source_a in sources or p.source_b in sources:
            raise ValueError("independent fit source")
        seen.add(p.group);sources.update((p.source_a,p.source_b))
        n=len(p.active)
        locations=[i for i in range(len(p.passive)-n+1) if p.passive[i:i+n]==p.active]
        if len(locations)!=1:continue
        i=locations[0]
        if n==len(p.passive):continue
        for r in (Rule((),(),0),Rule(p.passive[:i],p.passive[i+n:],1)):
            evidence.setdefault(r,set()).add(p.group)
    rules=tuple(sorted((r for r,g in evidence.items() if len(g)>=2),key=lambda r:repr(r)))
    if not rules:raise ValueError("no independent grammar")
    g=Grammar(rules,tuple(sorted(seen)),tuple(sorted(sources)))
    object.__setattr__(g,"_seal",g.digest)
    return g


@dataclass(frozen=True)
class Observation:
    source:str
    group:str
    kind:str
    view:tuple
    label:str
    revision:int=0
    def __post_init__(self):
        if any(type(s) is not str or not s for s in (self.source,self.group,self.label)) or self.kind not in ("predicate","scope") or type(self.revision) is not int or self.revision<0 or type(self.view) is not tuple or not 1<=len(self.view)<=128:
            raise ValueError("typed source observation")
        _pin(self.source)
        for p in self.view:_point(p)


@dataclass(frozen=True)
class Memory:
    rows:tuple=()
    retired:tuple=()
    @property
    def digest(self):return pin((tuple((r.source,r.group,r.kind,r.view,r.label,r.revision) for r in self.rows),self.retired))
    def write(self,r,*,expected_digest,expected_prior=None):
        if expected_digest!=self.digest or type(r) is not Observation:raise ValueError("CAS/source")
        if any(r.source==s or r.group==g for s,g in self.retired):raise ValueError("revoked source")
        rows={o.source:o for o in self.rows};old=rows.get(r.source)
        if old is not None:
            if old==r and expected_prior==old.revision:return self
            if r.revision!=old.revision+1 or expected_prior!=old.revision or r.group!=old.group:raise ValueError("revision")
        elif r.revision!=0 or expected_prior is not None:raise ValueError("new source revision")
        if any(x.group==r.group and x.source!=r.source for x in self.rows):raise ValueError("group alias")
        rows[r.source]=r
        return Memory(tuple(rows[k] for k in sorted(rows)),self.retired)
    def revoke(self,source,revision,*,expected_digest):
        if expected_digest!=self.digest:raise ValueError("CAS")
        r=next((x for x in self.rows if x.source==source),None)
        if r is None or r.revision!=revision:raise ValueError("stale revoke")
        return Memory(tuple(x for x in self.rows if x.source!=source),tuple(sorted((*self.retired,(r.source,r.group)))))
    def read(self,kind,view):
        found={}
        for r in self.rows:
            if r.kind==kind and r.view==view:found.setdefault(r.label,set()).add(r.group)
        if len(found)!=1:return None
        label,g=next(iter(found.items()))
        return label if len(g)>=2 else None


@dataclass(frozen=True)
class Candidate:
    status:str
    role:int|None
    predicate:str|None
    scope:str|None
    model_pin:str
    memory_pin:str
    view_pin:str
    vector_sha:str|None
    @property
    def execution_permitted(self):return False
    @property
    def fact_authority(self):return False


def read(grammar,memory,tokens,spans,receipt,*,expected_grammar,expected_memory,expected_source):
    vpin=input_pin(tokens,spans)
    def finish(s,r=None,p=None,c=None,vec=None):
        return Candidate(s,r,p,c,grammar.digest,memory.digest,vpin,
                         None if vec is None else sha256(np.asarray(vec,dtype="<f8").tobytes()).hexdigest())
    if type(grammar) is not Grammar or not grammar.current or grammar.digest!=expected_grammar or memory.digest!=expected_memory:return finish("foreign_or_stale")
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source:
        return finish("independent_context_required")
    if receipt.view_sha!=vpin:return finish("source_view_mismatch")
    pre,mid,post=segments(tokens,spans)
    if pre:return finish("unknown_prefix") # explicitly limited authored grammar
    scope=memory.read("scope",post)
    if scope is None:return finish("unknown_scope")
    if scope!=receipt.context:return finish("scope_disagreement")
    votes=set()
    for r in grammar.rules:
        if len(mid)<=len(r.before)+len(r.after):continue
        if mid[:len(r.before)]!=r.before:continue
        if r.after and mid[-len(r.after):]!=r.after:continue
        core=mid[len(r.before):len(mid)-len(r.after)]
        label=memory.read("predicate",core)
        if label is not None:votes.add((r.actor,label))
    if len(votes)!=1:return finish("unknown_orientation",c=scope)
    actor,pred=next(iter(votes))
    return finish("candidate_only",actor,pred,scope,arrange_slots(tokens,spans,actor))
