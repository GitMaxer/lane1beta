"""Immutable candidate relation/filler memory with independently witnessed factorization."""
from dataclasses import dataclass,field
import numpy as np
from ..purple_vsa2_compositional_source_p113.composition import pin,segments,Memory,Observation
from ..hmce.vsa2_projector.scope_contrast import _point,_pin
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from hashlib import sha256

@dataclass(frozen=True)
class Evidence:
    source:str
    group:str
    relation:str
    actor:int
    mid:tuple
    filler:tuple
    def __post_init__(self):
        _pin(self.source)
        if any(type(x) is not str or not x or len(x)>256 for x in (self.group,self.relation)) or type(self.actor) is not int or self.actor not in (0,1):
            raise ValueError("externally typed relation witness")
        if type(self.mid) is not tuple or type(self.filler) is not tuple or not 1<=len(self.filler)<len(self.mid)<=128:
            raise ValueError("bounded observed object span")
        for p in self.mid+self.filler:_point(p)

@dataclass(frozen=True)
class Pattern:
    before:tuple
    after:tuple
    relation:str
    actor:int
    groups:tuple


def split(e):
    n=len(e.filler)
    positions=[i for i in range(len(e.mid)-n+1) if e.mid[i:i+n]==e.filler]
    if len(positions)!=1:return None
    i=positions[0]
    if i==0 or i+n==len(e.mid):return None
    return e.mid[:i],e.mid[i+n:]

@dataclass(frozen=True)
class RelationMemory:
    evidence:tuple=()
    retired:tuple=()
    @property
    def digest(self):return pin((tuple((e.source,e.group,e.relation,e.actor,e.mid,e.filler) for e in self.evidence),self.retired))
    def write(self,rows,*,expected_digest):
        if expected_digest!=self.digest or type(rows) is not tuple or not rows:raise ValueError("CAS")
        seen={x.source for x in self.evidence};groups={x.group for x in self.evidence}
        seen.update(x[0] for x in self.retired);groups.update(x[1] for x in self.retired)
        for e in rows:
            if type(e) is not Evidence or e.source in seen or e.group in groups or split(e) is None:
                raise ValueError("independent qualified source shape")
            seen.add(e.source);groups.add(e.group)
        return RelationMemory(tuple(sorted(self.evidence+rows,key=lambda e:e.source)),self.retired)
    def revoke(self,source,*,expected_digest):
        if expected_digest!=self.digest:raise ValueError("CAS")
        old=next((x for x in self.evidence if x.source==source),None)
        if old is None:raise ValueError("unknown source")
        return RelationMemory(tuple(x for x in self.evidence if x.source!=source),tuple(sorted((*self.retired,(old.source,old.group)))))
    def patterns(self):
        support={}
        for e in self.evidence:
            before,after=split(e)
            support.setdefault((before,after),{}).setdefault((e.relation,e.actor),[]).append(e)
        rows=[]
        for (before,after),parts in support.items():
            if len(parts)!=1:continue # conflicting role or relation cannot qualify frame
            (rel,actor),e=next(iter(parts.items()))
            if len({x.group for x in e})<2 or len({x.filler for x in e})<2:continue
            rows.append(Pattern(before,after,rel,actor,tuple(sorted(x.group for x in e))))
        return tuple(sorted(rows,key=repr))


@dataclass(frozen=True)
class Candidate:
    status:str
    relation:str|None
    actor:int|None
    filler:str|None
    scope:str|None
    relation_pin:str
    anchor_pin:str
    block_sha:str|None
    @property
    def fact_authority(self):return False
    @property
    def execution_permitted(self):return False


def read(rel,anchors,tokens,spans,receipt,*,expected_relation,expected_anchor,expected_source):
    def finish(status,relation=None,actor=None,filler=None,scope=None,block=None):
        return Candidate(status,relation,actor,filler,scope,rel.digest,anchors.digest,block)
    if rel.digest!=expected_relation or anchors.digest!=expected_anchor:return finish("stale")
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=expected_source:return finish("independent_context_required")
    if receipt.view_sha!=input_pin(tokens,spans):return finish("source_view_mismatch")
    pre,mid,post=segments(tokens,spans)
    if pre:return finish("unknown_prefix")
    scope=anchors.read("scope",post)
    if scope is None:return finish("unknown_scope")
    if scope!=receipt.context:return finish("scope_disagreement")
    votes=set()
    for pat in rel.patterns():
        a,b=pat.before,pat.after
        if len(mid)<=len(a)+len(b) or mid[:len(a)]!=a or mid[-len(b):]!=b:continue
        f=mid[len(a):len(mid)-len(b)]
        label=anchors.read("predicate",f) # candidate lexical filler, never a factual predicate
        if label is not None:votes.add((pat.relation,pat.actor,label))
    if len(votes)!=1:return finish("unknown_or_conflict",scope=scope)
    relname,actor,fill=next(iter(votes))
    block=sha256(np.asarray(arrange_slots(tokens,spans,actor),dtype="<f8").tobytes()).hexdigest()
    return finish("candidate_only",relname,actor,fill,scope,block)
