"""M175 repeat-qualified active demonstration transcript.
Two separate measured current windows from the same participant must agree.
All requested demo sources are recorded, including unqualified measurements.
At least N independent qualified participants, no qualified disagreement.
The caller's acquisition boundary must provide the complete transcript.
A witnessed demonstration remains a candidate, not a fact about intent.
"""
from dataclasses import dataclass,field
from .active_demonstration_authority import DemonstrationAuthority,valid,seal
from .goal_context_owner import verify
from .intervention_geometry import _key,_pin,Prediction

@dataclass(frozen=True)
class TranscriptReceipt:
    pins:tuple
    request_pin:str
    current_groups:tuple
    observation_groups:tuple
    min_participants:int
    qualified_participants:int
    field:tuple
    proof:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('active-transcript.v1',self.pins,self.request_pin,self.current_groups,self.observation_groups,self.min_participants,self.qualified_participants,self.field,self.proof))

def admit(authority,request,current_groups,observation_groups,*,min_participants,expected_owner,expected_registry,expected_frames):
    if type(authority)is not DemonstrationAuthority or authority.pins!=(expected_owner,expected_registry,expected_frames):return None
    if type(min_participants)is not int or min_participants not in (1,2,3):return None
    if type(current_groups)is not tuple or len(current_groups)!=2 or type(observation_groups)is not tuple or not 1<=len(observation_groups)<=6:return None
    ids=current_groups+observation_groups
    if any(type(g)is not str for g in ids) or len(set(ids))!=len(ids):return None
    o,r,f=authority.owner,authority.registry,authority.frames
    try:
        verify(o,r,expected_owner,expected_registry)
        if not valid(f,expected_frames):return None
        req=_pin(('observed-request',_key(request)))
    except ValueError:return None
    inv={z.group:z for z in f.rows}
    if any(g in f.retired or g not in inv for g in ids):return None
    ca,cb=(inv[g] for g in current_groups);demo=tuple(inv[g] for g in observation_groups)
    if ca.role!='current' or cb.role!='current' or ca.participant!=cb.participant or any(z.role!='demonstration' or z.participant==ca.participant for z in demo):return None
    if len({z.participant for z in demo})>3:return None
    a,b=authority._physical(ca.raw);again,_=authority._physical(cb.raw)
    if a is None or again!=a:return None
    votes={}
    for z in demo:
        label,_=authority._physical(z.raw)
        if label is not None:votes.setdefault(z.participant,set()).add(label)
    all_labels={label for ls in votes.values() for label in ls}
    if len(votes)<min_participants or len(all_labels)!=1:return None
    goal=next(iter(all_labels));dead=set(o.retired)
    if a==goal or dead&set(o.global_groups):return None
    chart=next((c for c in o.charts if (c.state,c.goal)==(a,goal)),None)
    if chart is None or dead&set(chart.groups):return None
    chart_rows=dict(r.rows)
    proof=tuple(sorted({chart_rows[g] for g in set(o.global_groups+chart.groups)}|{inv[g].digest() for g in ids}))
    return seal(TranscriptReceipt(authority.pins,req,current_groups,observation_groups,min_participants,len(votes),tuple(map(float,chart.predict(b))),proof))
def resolve(authority,receipt,request,current_groups,observation_groups,*,expected_receipt,min_participants,expected_owner,expected_registry,expected_frames):
    if type(receipt)is not TranscriptReceipt or not valid(receipt,expected_receipt):return None
    candidate=admit(authority,request,current_groups,observation_groups,min_participants=min_participants,expected_owner=expected_owner,expected_registry=expected_registry,expected_frames=expected_frames)
    if candidate is None or candidate!=receipt or candidate.digest()!=expected_receipt:return None
    return Prediction('demonstrated_candidate',candidate.field,candidate.proof)
