"""M184 origin-aware agreement. Attested provenance, not demographic or
participant independence. Unknown/shared roots never become extra votes.
The root mapping is an external attestation; a concealed shared origin
or coordinated lie with false metadata is not identifiable from frames.
"""
from dataclasses import dataclass,field
from .active_demonstration_authority import seal,valid,DemonstrationAuthority
from .demonstration_transcript import admit,resolve,TranscriptReceipt
from .intervention_geometry import _pin,Prediction

@dataclass(frozen=True)
class OriginRegistry:
    frames_pin:str
    attestation_pin:str
    roots:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('demo-origin-registry.v1',self.frames_pin,self.attestation_pin,self.roots))

def register_origins(authority,roots,*,expected_frames,attestation_pin):
    if type(authority)is not DemonstrationAuthority or authority.pins[2]!=expected_frames or not valid(authority.frames,expected_frames):
        raise ValueError('not current frames')
    if type(attestation_pin)is not str or len(attestation_pin)!=64 or any(c not in '0123456789abcdef' for c in attestation_pin):raise ValueError('invalid external attestation')
    roots=tuple(roots);demo={r.group for r in authority.frames.rows if r.role=='demonstration'}
    if any(type(x)is not tuple or len(x)!=2 or type(x[0])is not str or (x[1] is not None and (type(x[1])is not str or not x[1] or len(x[1])>256)) for x in roots):raise ValueError('invalid origin map')
    if len(roots)!=len(demo) or {k for k,v in roots}!=demo:raise ValueError('complete demo origin attestation required')
    return seal(OriginRegistry(expected_frames,attestation_pin,tuple(sorted(roots))))

@dataclass(frozen=True)
class OriginReceipt:
    transcript:TranscriptReceipt
    origin_pin:str
    qualified_roots:tuple
    min_roots:int
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('origin-bound-transcript.v1',self.transcript.digest(),self.origin_pin,self.qualified_roots,self.min_roots))

def admit_origin(authority,origins,request,current_groups,observation_groups,*,expected_origin,min_roots,**kw):
    if type(origins)is not OriginRegistry or not valid(origins,expected_origin) or origins.frames_pin!=kw.get('expected_frames') or type(min_roots)is not int or min_roots not in (1,2,3):return None
    tr=admit(authority,request,current_groups,observation_groups,**kw)
    if tr is None:return None
    inv={r.group:r for r in authority.frames.rows};mapping=dict(origins.roots)
    # Count distinct roots only among qualified physical evidence.
    groups=set()
    # Do not let one participant's multiple windows multiply origin votes.
    per_person={}
    for g in observation_groups:
        z=inv[g];label,_=authority._physical(z.raw)
        root=mapping.get(g)
        if label is not None and root is not None:per_person.setdefault(z.participant,set()).add(root)
    # Per-person roots can bridge otherwise separate families: collapse
    # all roots seen from that single person into one connected component.
    components=[]
    for roots in per_person.values():
        hits=[c for c in components if c&roots]
        merged=set(roots)
        for c in hits:merged.update(c);components.remove(c)
        components.append(merged)
    if len(components)<min_roots:return None
    return seal(OriginReceipt(tr,expected_origin,tuple(sorted(tuple(sorted(c)) for c in components)),min_roots))

def resolve_origin(authority,origins,receipt,request,current_groups,observation_groups,*,expected_receipt,expected_origin,min_roots,**kw):
    if type(receipt)is not OriginReceipt or not valid(receipt,expected_receipt):return None
    fresh=admit_origin(authority,origins,request,current_groups,observation_groups,expected_origin=expected_origin,min_roots=min_roots,**kw)
    if fresh is None or fresh!=receipt or fresh.digest()!=expected_receipt:return None
    p=resolve(authority,receipt.transcript,request,current_groups,observation_groups,expected_receipt=receipt.transcript.digest(),**kw)
    if p is None:return None
    return Prediction('origin_qualified_candidate',p.vector,p.source_pins+(_pin(('origin-attestation',expected_origin)),))
