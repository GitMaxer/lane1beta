"""One owner, stable semantic coordinate, source-qualified domain alias read."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_domain_alias_p139.alias import read_alias
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt,Result
from ..purple_vsa2_compositional_source_p113.composition import Memory as AnchorMemory,point
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..global_merge.experience_core import ExperienceCore
from ..hkb.superposition import Memory,_probe,values
from ..hkb.joint import factual

@dataclass(frozen=True)
class Reader:
    owner_sha:str
    schema_sha:str
    m256:Memory
    m512:Memory
    @classmethod
    def compile(cls,core,registry,*,expected_owner,expected_schema):
        if type(core) is not ExperienceCore or core.digest()!=expected_owner or type(registry) is not Registry or registry.digest()!=expected_schema:
            raise ValueError("current one owner and registered semantic schema")
        _,body,_,_,_=core._active()
        a=Memory.acquire(body,(registry.family,),width=256);b=Memory.acquire(body,(registry.family,),width=512)
        if core.digest()!=expected_owner:raise ValueError("owner changed")
        return cls(expected_owner,expected_schema,a,b)
    def read(self,core,registry,grammar,lexical,domain,scope,connector,aware,names,tokens,spans,ctx,location,*,expected_source,expected_pins,expected_names):
        if type(core) is not ExperienceCore or core.digest()!=self.owner_sha:return Result("stale_owner","not_read")
        if type(registry) is not Registry or registry.digest()!=self.schema_sha:return Result("stale_schema","not_read")
        _,body,_,_,_=core._active()
        if self.m256.owner is not body or self.m512.owner is not body:return Result("foreign_owner","not_read")
        if type(names) is not AnchorMemory or names.digest!=expected_names:return Result("stale_identity_lane","not_read")
        if type(location) is not LocationReceipt or location.source_sha!=expected_source or location.view_sha!=input_pin(tokens,spans):
            return Result("foreign_location","not_read")
        used_s=set(grammar.sources);used_g=set(grammar.groups)
        for m in (lexical,domain,scope,connector,aware.memory):
            for r in m.rows:used_s.add(r.source);used_g.add(r.group)
            for a,b in m.retired:used_s.add(a);used_g.add(b)
        for r in aware.aliases.rows:used_s.update((r.source_a,r.source_b));used_g.add(r.group)
        for a,b,g in aware.aliases.retired:used_s.update((a,b));used_g.add(g)
        if any(r.source in used_s or r.group in used_g for r in names.rows) or any(a in used_s or b in used_g for a,b in names.retired):
            raise ValueError("identity source reuse")
        q=read_alias(grammar,lexical,domain,scope,connector,aware,tokens,spans,ctx,
                     expected_source=expected_source,expected_pins=expected_pins)
        if q.status!="candidate_only":return Result("no_query",q.status)
        if q.scope!=location.scope:return Result("scope_disagreement",q.status)
        a,b=spans[q.role];actor=names.read("predicate",tuple(point(x) for x in np.asarray(tokens)[a:b]))
        if actor is None:return Result("unknown_identity",q.status)
        try:key=registry.key(location.scope,location.context,location.time,q.sense,actor,expected_schema=self.schema_sha)
        except ValueError:return Result("unqualified_schema",q.status)
        truth=factual(body,_probe(key));f=truth.evidence
        if core.digest()!=self.owner_sha:raise ValueError("owner changed")
        if f.status!="observed":return Result(f.status,q.status,key,frame=f.wire())
        a=self.m256.recover(key);b=self.m512.recover(key)
        if a[0]!=b[0] or a[0]!="recovered":return Result("field_unavailable",q.status,key,frame=f.wire())
        av,bv=values(a[1]),values(b[1]);tv=values(truth.paired)
        if av.shape!=bv.shape or av.shape!=tv.shape or not np.allclose(av,bv,rtol=0.,atol=1e-8) or not np.allclose(av,tv,rtol=0.,atol=1e-8):
            return Result("distributed_interference",q.status,key,frame=f.wire())
        return Result("observed_in_scope",q.status,key,f.identity,tuple(map(float,av)),f.wire())
