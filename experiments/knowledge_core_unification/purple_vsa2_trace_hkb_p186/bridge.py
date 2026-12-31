"""Observed rolling trace navigation; factual authority stays in HKB."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import event
from ..purple_vsa2_relative_trace_p179.relative import Relative,read as trace_read
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt,Result
from ..purple_vsa2_compositional_source_p113.composition import Memory
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..hkb.superposition import _probe,values
from ..hkb.joint import factual
from ..global_merge.experience_core import ExperienceCore
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry

@dataclass(frozen=True,init=False)
class ObservedTrace:
    plan:object
    names:Memory
    refs:Memory
    trace:Relative
    context:str
    @classmethod
    def _mk(cls,plan,names,refs,trace,context):
        x=object.__new__(cls)
        for k,v in dict(plan=plan,names=names,refs=refs,trace=trace,context=context).items():object.__setattr__(x,k,v)
        return x
    @classmethod
    def create(cls,plan,names,refs,rows,*,context,seed):
        if type(names) is not Memory or type(refs) is not Memory:raise ValueError('independent source lanes')
        used_s=set(plan.grammar.sources);used_g=set(plan.grammar.groups)
        for m in (plan.lexical,plan.domain,plan.scope,plan.connector,plan.aware.memory,names,refs):
            for r in m.rows:
                if r.source in used_s or r.group in used_g:raise ValueError('cross lane source')
                used_s.add(r.source);used_g.add(r.group)
            for a,b in m.retired:
                if a in used_s or b in used_g:raise ValueError('retired source reuse')
                used_s.add(a);used_g.add(b)
        for r in plan.aware.aliases.rows:
            if r.source_a in used_s or r.source_b in used_s or r.group in used_g:raise ValueError('alias reuse')
            used_s.update((r.source_a,r.source_b));used_g.add(r.group)
        if not 1<=len(rows)<=16:raise ValueError('trace bound')
        E=[]
        for i,((v,sp,r,h),loc) in enumerate(rows):
            if type(loc) is not LocationReceipt or loc.source_sha!=h or loc.view_sha!=input_pin(v,sp) or loc.scope!=r.context or loc.context!=context or loc.time!=i:raise ValueError('prior source location')
            E.append(event(plan,names,v,sp,r,h,i))
        ids=tuple(sorted({r.label for r in names.rows}));T=Relative.compile(tuple(E),ids,256,seed,16,tuple(e.source for e in E));return cls._mk(plan,names,refs,T,context)
    def append(self,row,loc,*,expected_trace):
        v,sp,r,h=row;i=self.trace.events[-1].ordinal+1
        if type(loc) is not LocationReceipt or loc.source_sha!=h or loc.view_sha!=input_pin(v,sp) or loc.scope!=r.context or loc.context!=self.context or loc.time!=i:raise ValueError('prior source location')
        e=event(self.plan,self.names,v,sp,r,h,i);return self._mk(self.plan,self.names,self.refs,self.trace.append(e,expected_current=expected_trace),self.context)

@dataclass(frozen=True)
class Navigator:
    trace:ObservedTrace
    reader:Reader
    @classmethod
    def compile(cls,T,owner,registry,*,expected_trace,expected_owner,expected_schema):
        if type(T) is not ObservedTrace or T.trace.pin!=expected_trace:raise ValueError('current observed trace')
        return cls(T,Reader.compile(owner,registry,expected_owner=expected_owner,expected_schema=expected_schema))
    def read(self,owner,registry,row,loc,*,expected_trace,expected_names,expected_refs,expected_source_pin):
        T=self.trace;R=self.reader;P=T.plan;v,sp,r,h=row
        if type(owner) is not ExperienceCore or owner.digest()!=R.owner_sha:return Result('stale_owner','not_read')
        if type(registry) is not Registry or registry.digest()!=R.schema_sha:return Result('stale_schema','not_read')
        if expected_source_pin!=P.digest:return Result('stale_source','not_read')
        if type(loc) is not LocationReceipt or loc.source_sha!=h or loc.view_sha!=input_pin(v,sp) or loc.context!=T.context:return Result('foreign_location','not_read')
        q=trace_read(T.trace,P,T.names,T.refs,v,sp,r,h,expected_trace=expected_trace,expected_names=expected_names,expected_refs=expected_refs,ordinal=loc.time)
        if q.status!='hypothesis_only':return Result('no_query',q.status)
        source=P.read(v,sp,r,expected_source=h,expected_pins=P.pins,expected_plan=P.digest)
        if source.status!='candidate_only' or source.scope!=loc.scope:return Result('scope_disagreement',source.status)
        _,body,_,_,_=owner._active()
        if R.m256.owner is not body or R.m512.owner is not body:return Result('foreign_owner','not_read')
        try:key=registry.key(loc.scope,loc.context,loc.time,source.sense,q.actor,expected_schema=R.schema_sha)
        except ValueError:return Result('unqualified_schema',source.status)
        truth=factual(body,_probe(key));f=truth.evidence
        if f.status!='observed':return Result(f.status,source.status,key,frame=f.wire())
        a,b=R.m256.recover(key),R.m512.recover(key)
        if a[0]!=b[0] or a[0]!='recovered':return Result('field_unavailable',source.status,key,frame=f.wire())
        av,bv,tv=values(a[1]),values(b[1]),values(truth.paired)
        if av.shape!=bv.shape or av.shape!=tv.shape or not np.allclose(av,bv,rtol=0.,atol=1e-8) or not np.allclose(av,tv,rtol=0.,atol=1e-8):return Result('distributed_interference',source.status,key,frame=f.wire())
        if owner.digest()!=R.owner_sha:raise ValueError('owner changed')
        return Result('observed_in_scope',source.status,key,f.identity,tuple(map(float,av)),f.wire())
