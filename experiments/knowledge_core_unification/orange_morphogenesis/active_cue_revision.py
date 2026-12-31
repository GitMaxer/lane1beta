"""M183 explicit retirement + independently observed replacement, atomic.
A correction is not inferred from agreement alone. The authority must
supply an independently adjudicated current retirement and new transcript;
conflicting remaining observed cues still abstain.
"""
from copy import deepcopy
from dataclasses import dataclass,field
from .active_cue_microzone import ActiveCueMemory
from .active_demonstration_authority import seal
from .intervention_geometry import _pin

@dataclass(frozen=True)
class RevisionReceipt:
    old_pin:str
    new_pin:str
    request:tuple
    retired_observations:tuple
    replacement_observation:str
    protected_fields:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('active-cue-revision.v1',self.old_pin,self.new_pin,self.request,self.retired_observations,self.replacement_observation,self.protected_fields))

def _identity(o):return o.request,o.current_groups,o.transcript_groups,o.min_participants

def revise(memory,new_authority,receipt,request,current_groups,transcript_groups,*,expected,min_participants):
    if type(memory)is not ActiveCueMemory or memory.pin()!=expected:raise ValueError('stale memory revision')
    # Private staged owner: all validation occurs before original mutation.
    stage=deepcopy(memory);before=memory._observations;fields=dict(memory.fields())
    p=stage.refresh(new_authority,expected=expected)
    remaining={_identity(o) for o in stage._observations}
    removed=tuple(o for o in before if _identity(o) not in remaining)
    if not any(o.request==request for o in removed):raise ValueError('no adjudicated retirement for corrected request')
    if not new_authority.frames.retired or not set(new_authority.frames.retired)-set(memory._authority.frames.retired):
        raise ValueError('explicit new retired observation required')
    pre={_identity(o) for o in stage._observations}
    p2=stage.acquire(receipt,request,current_groups,transcript_groups,expected=p,min_participants=min_participants)
    if p2 is None:raise ValueError('replacement transcript not current or already acquired')
    added=[o for o in stage._observations if _identity(o) not in pre]
    if len(added)!=1:raise ValueError('replacement inventory mismatch')
    affected={o.target for o in removed}|{added[0].target};after=dict(stage.fields())
    protected=tuple(sorted((s,_pin(('active-cue-field',z))) for s,z in fields.items() if s not in affected))
    if any(s not in after or _pin(('active-cue-field',after[s]))!=h for s,h in protected):raise ValueError('unrelated geometry changed')
    if memory.pin()!=expected:raise ValueError('concurrent revision')
    memory._authority=stage._authority;memory._observations=stage._observations;memory._generation=stage._generation
    assert memory.pin()==p2
    return seal(RevisionReceipt(expected,p2,request,tuple(sorted(o.digest() for o in removed)),added[0].digest(),protected))
