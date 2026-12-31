"""Peeling source snapshot and independently pinned actual HKB reading."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_parallel_cancel_p163.parallel import peel
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt,Result
from ..purple_vsa2_compositional_source_p113.composition import Memory as AnchorMemory,point
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..hkb.superposition import _probe,values
from ..hkb.joint import factual
from ..global_merge.experience_core import ExperienceCore
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry

@dataclass(frozen=True)
class PeelingCode:
    base:object
    @property
    def page(self):return self.base.page
    @property
    def pin(self):return _pin(('P164',self.base.pin,'parallel-peel'))
    def read_batch(self,keys,*,expected_page,expected_code):
        if expected_code!=self.pin:raise ValueError('stale peel algorithm pin')
        return peel(self.base,keys,expected_page=expected_page,expected_code=self.base.pin)

@dataclass(frozen=True)
class Source:
    snapshot:Snapshot
    @property
    def pin(self):return _pin(('P164-source',self.snapshot.pin,PeelingCode(self.snapshot.batch.code).pin))
    def read(self,rows,*,expected_current,expected_algorithm):
        from ..purple_vsa2_context_consensus_p125.multi import Candidate
        if expected_current!=self.snapshot.pin or expected_algorithm!=self.pin:return [Candidate('stale_lane') for _ in rows],0
        p=self.snapshot.plan;c=PeelingCode(self.snapshot.batch.code);return Batch(p,c).read(rows,expected_pins=p.pins,expected_plan=p.digest,expected_code=c.pin)

@dataclass(frozen=True)
class FactBatch:
    source:Source
    reader:Reader
    names:AnchorMemory
    names_pin:str
    @classmethod
    def compile(cls,source,owner,registry,names,*,expected_current,expected_algorithm,expected_owner,expected_schema,expected_names):
        if type(source) is not Source or source.snapshot.pin!=expected_current or source.pin!=expected_algorithm or type(names) is not AnchorMemory or names.digest!=expected_names:raise ValueError('current source/identity pins')
        p=source.snapshot.plan;used_s=set(p.grammar.sources);used_g=set(p.grammar.groups)
        for m in (p.lexical,p.domain,p.scope,p.connector,p.aware.memory):
            for r in m.rows:used_s.add(r.source);used_g.add(r.group)
            for a,b in m.retired:used_s.add(a);used_g.add(b)
        for r in p.aware.aliases.rows:used_s.update((r.source_a,r.source_b));used_g.add(r.group)
        for a,b,g in p.aware.aliases.retired:used_s.update((a,b));used_g.add(g)
        if any(r.source in used_s or r.group in used_g for r in names.rows) or any(a in used_s or b in used_g for a,b in names.retired):raise ValueError('independent identity sources')
        return cls(source,Reader.compile(owner,registry,expected_owner=expected_owner,expected_schema=expected_schema),names,expected_names)
    def read(self,owner,registry,rows,locations,*,expected_current,expected_algorithm,expected_names):
        n=len(rows)
        if len(locations)!=n:raise ValueError('locations')
        R=self.reader
        if type(owner) is not ExperienceCore or owner.digest()!=R.owner_sha:return [Result('stale_owner','not_read') for _ in rows]
        if type(registry) is not Registry or registry.digest()!=R.schema_sha:return [Result('stale_schema','not_read') for _ in rows]
        if expected_names!=self.names_pin:return [Result('stale_identity_lane','not_read') for _ in rows]
        _,body,_,_,_=owner._active()
        if R.m256.owner is not body or R.m512.owner is not body:return [Result('foreign_owner','not_read') for _ in rows]
        qs,_=self.source.read(rows,expected_current=expected_current,expected_algorithm=expected_algorithm);out=[]
        for (v,sp,ctx,h),loc,q in zip(rows,locations,qs):
            if type(loc) is not LocationReceipt or loc.source_sha!=h or loc.view_sha!=input_pin(v,sp):out.append(Result('foreign_location','not_read'));continue
            if q.status!='candidate_only':out.append(Result('no_query',q.status));continue
            if q.scope!=loc.scope:out.append(Result('scope_disagreement',q.status));continue
            a,b=sp[q.role];actor=self.names.read('predicate',tuple(point(x) for x in np.asarray(v)[a:b]))
            if actor is None:out.append(Result('unknown_identity',q.status));continue
            try:key=registry.key(loc.scope,loc.context,loc.time,q.sense,actor,expected_schema=R.schema_sha)
            except ValueError:out.append(Result('unqualified_schema',q.status));continue
            truth=factual(body,_probe(key));f=truth.evidence
            if f.status!='observed':out.append(Result(f.status,q.status,key,frame=f.wire()));continue
            x,y=R.m256.recover(key),R.m512.recover(key)
            if x[0]!=y[0] or x[0]!='recovered':out.append(Result('field_unavailable',q.status,key,frame=f.wire()));continue
            av,bv,tv=values(x[1]),values(y[1]),values(truth.paired)
            if av.shape!=bv.shape or av.shape!=tv.shape or not np.allclose(av,bv,rtol=0.,atol=1e-8) or not np.allclose(av,tv,rtol=0.,atol=1e-8):out.append(Result('distributed_interference',q.status,key,frame=f.wire()));continue
            out.append(Result('observed_in_scope',q.status,key,f.identity,tuple(map(float,av)),f.wire()))
        if owner.digest()!=R.owner_sha:raise ValueError('owner changed during batch')
        return out
