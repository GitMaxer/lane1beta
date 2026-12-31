"""Witness-qualified ordinal-role path memory, candidate only."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..purple_vsa2_compositional_source_p113.composition import point
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin,ContextReceipt

@dataclass(frozen=True)
class Event:
    source:str
    view:str
    ordinal:int
    actor:str
    patient:str
    scope:str
    sense:str

@dataclass(frozen=True)
class Candidate:
    status:str
    actor:str|None=None
    patient:str|None=None
    reference:str|None=None
    fact_authority:bool=False
    execution_permitted:bool=False

def name_read(lane,v,span):
    a,b=span;return lane.read('predicate',tuple(point(t) for t in np.asarray(v)[a:b]))
def event(plan,names,v,sp,r,h,ordinal):
    q=plan.read(v,sp,r,expected_source=h,expected_pins=plan.pins,expected_plan=plan.digest)
    if q.status!='candidate_only':raise ValueError('qualified observed prior source')
    a=name_read(names,v,sp[q.role]);b=name_read(names,v,sp[1-q.role])
    if a is None or b is None:raise ValueError('prior identity')
    return Event(h,input_pin(v,sp),ordinal,a,b,q.scope,q.sense)
def code(seed,width,kind,label):
    h=sha256(repr((seed,width,kind,label)).encode()).digest();g=np.random.default_rng(int.from_bytes(h[:8],'little'));return g.choice(np.array([-1,1],np.int16),width)

@dataclass(frozen=True)
class Trace:
    events:tuple
    identities:tuple
    width:int
    seed:int
    scope:str
    blob:bytes
    pin:str
    @classmethod
    def compile(cls,events,identities,width,seed):
        if width not in (64,256) or not 1<=len(events)<=8 or len(set(identities))!=len(identities) or any(type(e) is not Event or e.ordinal!=i for i,e in enumerate(events)) or len({e.source for e in events})!=len(events) or len({e.scope for e in events})!=1:raise ValueError('independent ordered source trace')
        vec=np.zeros(width,np.int16)
        for e in events:
            for role,name in (('agent',e.actor),('patient',e.patient)):
                if name not in identities:raise ValueError('identity inventory')
                vec+=code(seed,width,'role',role)*code(seed,width,'ordinal',e.ordinal)*code(seed,width,'identity',name)
        blob=vec.astype('<i2').tobytes();pin=_pin(('P177',width,seed,tuple((e.source,e.view,e.ordinal,e.actor,e.patient,e.scope,e.sense) for e in events),identities,sha256(blob).hexdigest()))
        return cls(events,identities,width,seed,events[0].scope,blob,pin)
    def retrieve(self,ref):
        when,role=ref.split('-');i=0 if when=='first' else len(self.events)-1 if when=='previous' else None
        if i is None or role not in ('agent','patient'):return None
        v=np.frombuffer(self.blob,dtype='<i2')*code(self.seed,self.width,'role',role)*code(self.seed,self.width,'ordinal',i)
        ranks=sorted(((int(v.astype(np.int64)@code(self.seed,self.width,'identity',s).astype(np.int64)),s) for s in self.identities),reverse=True)
        if ranks[0][0]<self.width//2 or len(ranks)>1 and ranks[0][0]-ranks[1][0]<self.width//4:return None
        # Independent event record only vetoes mismatched numerical winner.
        truth=self.events[i].actor if role=='agent' else self.events[i].patient
        return ranks[0][1] if ranks[0][1]==truth else None

def read(trace,plan,names,refs,v,sp,r,h,*,expected_trace,expected_names,expected_refs,ordinal):
    if expected_trace!=trace.pin or expected_names!=names.digest or expected_refs!=refs.digest or ordinal!=len(trace.events):return Candidate('stale_trace')
    q=plan.read(v,sp,r,expected_source=h,expected_pins=plan.pins,expected_plan=plan.digest)
    if q.status!='candidate_only' or q.scope!=trace.scope:return Candidate('source_or_scope_refused')
    values=[];refs_seen=[]
    for i in (q.role,1-q.role):
        ref=name_read(refs,v,sp[i]);name=name_read(names,v,sp[i])
        if (ref is None)==(name is None):return Candidate('unknown_or_ambiguous_identity')
        if ref is not None:
            name=trace.retrieve(ref)
            if name is None:return Candidate('interference')
            refs_seen.append(ref)
        values.append(name)
    if len(refs_seen)!=1:return Candidate('one_reference_required')
    return Candidate('hypothesis_only',*values,refs_seen[0])
