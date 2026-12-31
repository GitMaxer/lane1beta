"""One-owner read-only qualified sense address; no observation writer."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_consensus_p125.multi import read_multi
from ..purple_vsa2_compositional_source_p113.composition import Memory as AnchorMemory,point
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..global_merge.experience_core import ExperienceCore
from ..hkb.superposition import Memory,_probe,values
from ..hkb.joint import factual

@dataclass(frozen=True)
class LocationReceipt:
    scope:str
    context:str
    time:int
    source_sha:str
    view_sha:str
    origin:str="observed"
    def __post_init__(self):
        if any(type(s) is not str or not s or len(s)>256 for s in (self.scope,self.context)) or type(self.time) is not int or self.time<0 or self.origin!="observed":
            raise ValueError("observed location")
        for p in (self.source_sha,self.view_sha):
            if type(p) is not str or len(p)!=64 or any(c not in "0123456789abcdef" for c in p):raise ValueError("location receipt SHA")
    @classmethod
    def from_observation(cls,scope,context,time,source_sha,tokens,spans):
        return cls(scope,context,time,source_sha,input_pin(tokens,spans))

@dataclass(frozen=True)
class Result:
    status:str
    candidate_status:str
    key:tuple|None=None
    identity:str|None=None
    field:tuple|None=None
    frame:bytes|None=None
    execution_permitted:bool=False

@dataclass(frozen=True)
class Reader:
    owner_sha:str
    m256:Memory
    m512:Memory
    @classmethod
    def compile(cls,core,predicates,*,expected_owner):
        if type(core) is not ExperienceCore or core.digest()!=expected_owner:raise ValueError("stale owner")
        _,body,_,_,_=core._active()
        a=Memory.acquire(body,predicates,width=256);b=Memory.acquire(body,predicates,width=512)
        if core.digest()!=expected_owner:raise ValueError("owner changed")
        return cls(expected_owner,a,b)
    def read(self,core,grammar,lexical,domain,scope,connector,compiled,names,tokens,spans,ctx,location,*,expected_source,expected_pins,expected_names):
        if type(core) is not ExperienceCore or core.digest()!=self.owner_sha: return Result("stale_owner","not_read")
        _,body,_,_,_=core._active()
        if self.m256.owner is not body or self.m512.owner is not body:return Result("foreign_owner","not_read")
        if type(names) is not AnchorMemory or names.digest!=expected_names:return Result("stale_identity_lane","not_read")
        if type(location) is not LocationReceipt or location.source_sha!=expected_source or location.view_sha!=input_pin(tokens,spans):
            return Result("foreign_location","not_read")
        # No source/group may vote twice in the identity and semantic lanes.
        used_s=set(grammar.sources);used_g=set(grammar.groups)
        for m in (lexical,domain,scope,connector,compiled.memory):
            for r in m.rows:used_s.add(r.source);used_g.add(r.group)
            for a,b in m.retired:used_s.add(a);used_g.add(b)
        if any(r.source in used_s or r.group in used_g for r in names.rows) or any(a in used_s or b in used_g for a,b in names.retired):
            raise ValueError("identity source reuse")
        q=read_multi(grammar,lexical,domain,scope,connector,compiled,tokens,spans,ctx,
                     expected_source=expected_source,expected_pins=expected_pins)
        if q.status!="candidate_only":return Result("no_query",q.status)
        if q.scope!=location.scope:return Result("scope_disagreement",q.status)
        v=np.asarray(tokens);a,b=spans[q.role]
        actor=names.read("predicate",tuple(point(x) for x in v[a:b]))
        if actor is None:return Result("unknown_identity",q.status)
        if q.sense not in self.m256.predicates:return Result("unknown_schema",q.status)
        key=(location.scope,location.context,location.time,q.sense,"agent",actor,"patient")
        truth=factual(body,_probe(key))
        f=truth.evidence
        if core.digest()!=self.owner_sha:raise ValueError("owner changed")
        if f.status!="observed":return Result(f.status,q.status,key,frame=f.wire())
        a=self.m256.recover(key);b=self.m512.recover(key)
        if a[0]!=b[0] or a[0]!="recovered":
            return Result("field_unavailable",q.status,key,frame=f.wire())
        av,bv=values(a[1]),values(b[1])
        if av.shape!=bv.shape or av.shape!=values(truth.paired).shape or not np.allclose(av,bv,rtol=0.,atol=1e-8) or not np.allclose(av,values(truth.paired),rtol=0.,atol=1e-8):
            return Result("distributed_interference",q.status,key,frame=f.wire())
        return Result("observed_in_scope",q.status,key,f.identity,tuple(map(float,av)),f.wire())
