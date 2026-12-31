"""Separate structural orientation from externally witnessed predicate type.

No prediction writes. Immutable source journal and exact CAS. A known frame
cannot borrow predicate meaning from geometry; unknown predicates abstain.
This intentionally trades open-world coverage for a bounded, revisable
candidate path. Source annotations are externally supplied, not authenticated.
"""
from dataclasses import dataclass
from functools import cached_property
from .learner import digest,route,Source
from ...global_merge.role_frame_chart import RoleFrameBlock
from ..vsa2_residual.block_operator import ROLE_SCHEMA
from ..vsa2_projector.scoped_orientation_bank import input_pin

def signature(src):
    marks=sorted((*[(a,b,f'M{i}') for i,(a,b) in enumerate(src.spans)],(*src.predicate,'P')))
    out=[];start=0
    for a,b,key in marks:
        out.append((key,src.ids[start:a]));start=b
    return digest((out,src.ids[start:]))
@dataclass(frozen=True)
class FrameQualification:
    admitted:tuple
    evidence:tuple
    def __post_init__(self):
        object.__setattr__(self,'admitted',tuple(tuple(v) for v in self.admitted))
        object.__setattr__(self,'evidence',tuple(tuple(v) for v in self.evidence))
    @cached_property
    def pin(self):return digest((self.admitted,self.evidence))
    @classmethod
    def create(cls,fit,cal):
        fit,cal=tuple(fit),tuple(cal)
        if {x.group for x in fit}&{x.group for x in cal} or len({x.source.observation_pin for x in fit+cal})!=len(fit+cal):raise ValueError('split leakage')
        def assemble(rows):
            d={}
            for r in rows:d.setdefault(signature(r.source),[]).append((r.group,r.actor))
            return d
        a,b=assemble(fit),assemble(cal);out=[]
        for k,r in a.items():
            s=b.get(k,[]);ys={v for _,v in r+s}
            if len({g for g,v in r})>=2 and len({g for g,v in s})>=2 and len(ys)==1 and next(iter(ys)) in (0,1):
                out.append((k,next(iter(ys))))
        return cls(tuple(sorted(out)),tuple(sorted((r.group,r.source.pin,r.actor) for r in fit+cal)))
@dataclass(frozen=True)
class Witness:
    group:str
    source:Source
    kind:str
    origin:str='observed'
    def __post_init__(self):
        if type(self.group) is not str or not self.group or type(self.source) is not Source or self.kind not in ('directional','unqualified') or self.origin!='observed':raise ValueError('independent predicate evidence')
    @property
    def predicate(self):
        a,b=self.source.predicate;return self.source.ids[a:b]
    @cached_property
    def pin(self):return digest((self.group,self.source.pin,self.kind,self.origin))
@dataclass(frozen=True)
class Ledger:
    journal:tuple=()
    revoked:tuple=()
    def __post_init__(self):
        object.__setattr__(self,'journal',tuple(self.journal));object.__setattr__(self,'revoked',tuple(self.revoked))
        if any(type(w) is not Witness for w in self.journal):raise ValueError('typed evidence journal')
        ids={w.pin for w in self.journal}
        if len(ids)!=len(self.journal) or len({w.source.observation_pin for w in self.journal})!=len(self.journal) or len(set(self.revoked))!=len(self.revoked) or not set(self.revoked)<=ids:
            raise ValueError('invalid evidence journal')
    @cached_property
    def pin(self):return digest((tuple(w.pin for w in self.journal),self.revoked))
    def update(self,add=(),revoke=(),*,expected_pin):
        add,revoke=tuple(add),tuple(revoke)
        if expected_pin!=self.pin:raise ValueError('stale predicate memory')
        if any(type(w) is not Witness for w in add):raise ValueError('observed evidence required')
        allw=self.journal+add;ids={w.pin for w in allw}
        if len(ids)!=len(allw) or len({w.source.observation_pin for w in allw})!=len(allw) or set(revoke)&set(self.revoked) or not set(revoke)<=ids or len(set(revoke))!=len(revoke):
            raise ValueError('duplicate or invalid source revision')
        return Ledger(allw,tuple(sorted(self.revoked+revoke)))
    def read(self,src):
        a,b=src.predicate;pred=src.ids[a:b];rows=[w for w in self.journal if w.pin not in self.revoked and w.predicate==pred]
        kinds={w.kind for w in rows}
        if len(kinds)!=1 or len({w.group for w in rows})<2:return 'unknown'
        return next(iter(kinds))
def guard(model,frames,ledger,src,receipt,*,expected_pin,expected_source_pin):
    actual=digest((model.pin,frames.pin,ledger.pin))
    view=input_pin(src.views,src.spans)
    def deny(s):return RoleFrameBlock(s,ROLE_SCHEMA,expected_pin,expected_source_pin,view,getattr(receipt,"context",None),None,None)
    if actual!=expected_pin:return deny('foreign_generation')
    q=route(model,src,receipt,expected_model_pin=model.pin,expected_source_pin=expected_source_pin)
    if q.actor is None:return q
    if dict(frames.admitted).get(signature(src))!=q.actor:return deny('unqualified_frame')
    if ledger.read(src)!='directional':return deny('unqualified_predicate')
    return RoleFrameBlock('candidate',ROLE_SCHEMA,actual,expected_source_pin,view,q.context,q.actor,q.vector,(frames.pin,ledger.pin))
