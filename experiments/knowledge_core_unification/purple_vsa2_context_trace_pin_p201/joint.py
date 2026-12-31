"""Correlated observed discourse alternatives; no marginal collapse."""
from dataclasses import dataclass
import math
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..global_merge.experience_core import ExperienceCore
from ..purple_vsa2_discourse_trace_p177.trace import name_read
from ..purple_vsa2_trace_hkb_p186.bridge import ObservedTrace
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..hkb.superposition import _probe,values
from ..hkb.joint import factual
import numpy as np

@dataclass(frozen=True)
class Branch:
    trace_pin:str
    mass:float
    status:str
    actor:str|None=None
    patient:str|None=None
    sense:str|None=None
    scope:str|None=None
    context:str|None=None
    frame:bytes|None=None
    field:tuple|None=None
@dataclass(frozen=True)
class Joint:
    status:str
    branches:tuple
    execution_permitted:bool=False
    fact_authority:bool=False

def generation(t):
    if type(t) is not ObservedTrace:raise ValueError("observed trace required")
    return (t.plan.digest,t.names.digest,t.refs.digest)
def envelope(t):return _pin(("purple.context-trace.v1",t.context,generation(t),t.trace.pin))

class JointNavigator:
    def __init__(self,owner,registry,*,expected_owner,expected_schema,expected_generation):
        if type(expected_generation) is not tuple or len(expected_generation)!=3 or any(type(x) is not str or len(x)!=64 for x in expected_generation):raise ValueError("qualified source generation")
        self.generation=expected_generation;self.reader=Reader.compile(owner,registry,expected_owner=expected_owner,expected_schema=expected_schema)
    def read(self,owner,registry,row,alternatives):
        if type(alternatives) is not tuple or not 1<=len(alternatives)<=8 or len({envelope(a[0]) for a in alternatives if type(a) is tuple and len(a)==4 and type(a[0]) is ObservedTrace})!=len(alternatives):raise ValueError('unique bounded alternatives')
        masses=[a[1] for a in alternatives]
        if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in masses) or not math.isclose(math.fsum(masses),1.,rel_tol=0.,abs_tol=1e-12):raise ValueError('externally supplied masses')
        R=self.reader
        if type(owner) is not ExperienceCore or type(registry) is not Registry or owner.digest()!=R.owner_sha or registry.digest()!=R.schema_sha:return Joint('stale',tuple(Branch(envelope(t),m,'stale') for t,m,*_ in alternatives))
        v,sp,r,h=row;_,body,_,_,_=owner._active()
        if R.m256.owner is not body or R.m512.owner is not body:raise ValueError('foreign owner')
        out=[]
        for T,m,loc,expected in alternatives:
            def finish(status,actor=None,patient=None,sense=None,scope=None,frame=None,field=None):return Branch(envelope(T),m,status,actor,patient,sense,scope,T.context,frame,field)
            if generation(T)!=self.generation or expected!=envelope(T) or type(loc) is not LocationReceipt or loc.source_sha!=h or loc.view_sha!=input_pin(v,sp) or loc.context!=T.context or loc.time!=T.trace.events[-1].ordinal+1:out.append(finish('foreign_or_stale_trace'));continue
            P=T.plan;q=P.read(v,sp,r,expected_source=h,expected_pins=P.pins,expected_plan=P.digest)
            if q.status!='candidate_only' or q.scope!=T.trace.scope or q.scope!=loc.scope:out.append(finish('source_or_scope_refused'));continue
            a=name_read(T.refs,v,sp[q.role]);b=name_read(T.refs,v,sp[1-q.role])
            if a is None or b is None:out.append(finish('unknown_reference'));continue
            actor=T.trace.retrieve(a);patient=T.trace.retrieve(b)
            if actor is None or patient is None:out.append(finish('interference'));continue
            try:key=registry.key(loc.scope,loc.context,loc.time,q.sense,actor,expected_schema=R.schema_sha)
            except ValueError:out.append(finish("unqualified_schema"));continue
            truth=factual(body,_probe(key));f=truth.evidence
            if f.status!='observed':out.append(finish(f.status,actor,patient,q.sense,q.scope,f.wire()));continue
            if f.identity!=patient:out.append(finish('patient_mismatch',actor,patient,q.sense,q.scope,f.wire()));continue
            x,y=R.m256.recover(key),R.m512.recover(key)
            if x[0]!='recovered' or y[0]!='recovered':out.append(finish('field_unavailable',actor,patient,q.sense,q.scope,f.wire()));continue
            av,bv,tv=values(x[1]),values(y[1]),values(truth.paired)
            if av.shape!=bv.shape or av.shape!=tv.shape or not np.allclose(av,bv,rtol=0.,atol=1e-8) or not np.allclose(av,tv,rtol=0.,atol=1e-8):out.append(finish('distributed_interference',actor,patient,q.sense,q.scope,f.wire()));continue
            out.append(finish('observed_branch',actor,patient,q.sense,q.scope,f.wire(),tuple(map(float,av))))
        if owner.digest()!=R.owner_sha:raise ValueError('owner changed during alternatives')
        if any(x.status!='observed_branch' for x in out):
            # Refuse the joint claim: retain only diagnostics and external masses,
            # do not expose a successful branch field as a substitute answer.
            return Joint('joint_refused',tuple(Branch(b.trace_pin,b.mass,b.status) for b in out))
        return Joint('observed_alternatives',tuple(out))
