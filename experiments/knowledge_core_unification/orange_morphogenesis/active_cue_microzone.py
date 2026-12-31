"""M181 source-observed active cue microzones.
Exact-form distributed 512D route only after current complete transcript;
no use of a caller-assigned category or hidden target. New source history
does not overwrite old learned geometry. Encoder owner supplies fixed BPE64
geometry and pin; no production activation or inferred-world fact promotion.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .local_dendritic_intervention import unit
from .active_demonstration_authority import DemonstrationAuthority
from .demonstration_transcript import admit,resolve,TranscriptReceipt
from .intervention_geometry import _key,_pin,Prediction
from .goal_context_owner import verify
from .active_demonstration_authority import valid,seal

@dataclass(frozen=True)
class CueObservation:
    request:tuple
    current_groups:tuple
    transcript_groups:tuple
    min_participants:int
    target:str
    vector:tuple
    receipt:TranscriptReceipt
    def digest(self):return _pin(('active-cue-observation.v1',self.request,self.current_groups,self.transcript_groups,self.min_participants,self.target,self.vector,self.receipt.digest()))

@dataclass(frozen=True)
class LearnedCueReceipt:
    memory_pin:str
    source_pins:tuple
    encoder_pin:str
    request_pin:str
    current_groups:tuple
    field:tuple
    proof:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('learned-cue-receipt.v1',self.memory_pin,self.source_pins,self.encoder_pin,self.request_pin,self.current_groups,self.field,self.proof))

class ActiveCueMemory:
    """Detached process-owned private source inventory. Bounded and explicit."""
    def __init__(self,authority,encode,encoder_pin,*,namespace=181101):
        if type(authority)is not DemonstrationAuthority or type(encoder_pin)is not str or len(encoder_pin)!=64 or not callable(encode):raise ValueError('canonical encoder owner')
        self._authority=authority;self._encode=encode;self._encoder_pin=encoder_pin;self._namespace=namespace;self._observations=();self._generation=0
        self._projection=np.random.default_rng(namespace).choice((-1.,1.),size=(512,64))/np.sqrt(512.)
        self._projection.setflags(write=False)
    def pin(self):return _pin(('active-cue-memory.v1',self._authority.pins,self._encoder_pin,self._namespace,self._generation,tuple(o.digest() for o in self._observations)))
    def _kw(self):
        p=self._authority.pins;return dict(expected_owner=p[0],expected_registry=p[1],expected_frames=p[2])
    def _vector(self,request):
        x=np.asarray(self._encode(_key(request)),float)
        if x.shape!=(64,) or not np.isfinite(x).all() or np.linalg.norm(x)<1e-12:raise ValueError('current numeric BPE64 cue')
        return unit(self._projection@unit(x))
    def _target(self,receipt):
        a=self._authority;inv={r.group:r for r in a.frames.rows};cur,x=a._physical(inv[receipt.current_groups[0]].raw)
        found=[c.goal for c in a.owner.charts if c.state==cur and tuple(map(float,c.predict(x)))==receipt.field]
        return found[0] if len(found)==1 else None
    def acquire(self,receipt,request,current_groups,transcript_groups,*,expected,min_participants):
        if self.pin()!=expected:raise ValueError('stale memory')
        if type(receipt)is not TranscriptReceipt:return None
        v=resolve(self._authority,receipt,request,current_groups,transcript_groups,expected_receipt=receipt.digest(),min_participants=min_participants,**self._kw())
        if v is None or v.execution_permitted:return None
        target=self._target(receipt)
        if target is None:return None
        z=CueObservation(request,current_groups,transcript_groups,min_participants,target,tuple(map(float,self._vector(request))),receipt)
        if any(o.receipt.digest()==receipt.digest() for o in self._observations):return None
        if len(self._observations)>=4096:raise ValueError('bounded memory')
        self._observations=tuple(sorted(self._observations+(z,),key=lambda o:o.digest()));self._generation+=1;return self.pin()
    def fields(self):
        out={}
        for o in self._observations:out.setdefault(o.target,[]).append(o.vector)
        return tuple(sorted((s,tuple(map(float,unit(np.sum(v,axis=0))))) for s,v in out.items()))
    def _candidate(self,request,current_groups):
        a=self._authority;inv={r.group:r for r in a.frames.rows};kw=self._kw()
        try:
            verify(a.owner,a.registry,kw['expected_owner'],kw['expected_registry'])
            if not valid(a.frames,kw['expected_frames']):return None
            z=self._vector(request)
        except (ValueError,TypeError):return None
        if type(current_groups)is not tuple or len(current_groups)!=2 or current_groups[0]==current_groups[1] or any(type(g)is not str or g not in inv or g in a.frames.retired for g in current_groups):return None
        r,s=(inv[g] for g in current_groups)
        # Repeated current physical state, from different windows of same participant.
        if r.role!='current' or s.role!='current' or r.participant!=s.participant:return None
        cur,x=a._physical(r.raw);again,_=a._physical(s.raw)
        if cur is None or again!=cur:return None
        # Compare distributed observed geometry; exact support with no
        # conflicting source is deliberately conservative.
        matches=[o for o in self._observations if float(np.asarray(o.vector)@z)>=1-1e-10]
        targets={o.target for o in matches}
        if len(targets)!=1:return None
        goal=next(iter(targets));rank=sorted((float(np.asarray(v)@z),s) for s,v in self.fields())[::-1]
        if not rank or rank[0][1]!=goal or rank[0][0]<1-1e-10 or (len(rank)>1 and rank[0][0]-rank[1][0]<=1e-8):return None
        if cur==goal or set(a.owner.global_groups)&set(a.owner.retired):return None
        c=next((c for c in a.owner.charts if (c.state,c.goal)==(cur,goal)),None)
        if c is None or set(c.groups)&set(a.owner.retired):return None
        proof={inv[g].digest() for g in current_groups};source_rows=dict(a.registry.rows)
        proof.update(source_rows[g] for g in set(a.owner.global_groups+c.groups))
        # Include all contributing matching observations, including their
        # complete transcripts and current source proofs.
        for o in matches:
            p=resolve(a,o.receipt,o.request,o.current_groups,o.transcript_groups,expected_receipt=o.receipt.digest(),min_participants=o.min_participants,**kw)
            if p is None:return None
            proof.update(p.source_pins)
        return tuple(map(float,c.predict(x))),tuple(sorted(proof))
    def query(self,request,current_groups,*,expected,expected_encoder):
        if expected!=self.pin() or expected_encoder!=self._encoder_pin:return None
        p=self._candidate(request,current_groups)
        if p is None:return None
        f,proof=p
        return seal(LearnedCueReceipt(expected,self._authority.pins,self._encoder_pin,_pin(('observed-request',request)),current_groups,f,proof))
    def resolve(self,receipt,request,current_groups,*,expected,expected_encoder,expected_receipt):
        if type(receipt)is not LearnedCueReceipt or not valid(receipt,expected_receipt):return None
        r=self.query(request,current_groups,expected=expected,expected_encoder=expected_encoder)
        if r is None or r!=receipt or r.digest()!=expected_receipt:return None
        return Prediction('learned_cue_candidate',r.field,r.proof)
    def refresh(self,new,*,expected):
        """Refit affected local cue inventory from requalified observations.
        New authority is externally current; old fields cannot be returned
        with an old receipt after this transaction.
        """
        if expected!=self.pin() or type(new)is not DemonstrationAuthority:raise ValueError('stale generation')
        # Only known retired sources; caller owns actual source update and
        # passed verified current generation. Never accept rollback.
        old=self._authority
        if old.registry.digest()!=new.registry.digest() or old.frames.source_pin!=new.frames.source_pin or tuple(r.digest() for r in old.frames.rows)!=tuple(r.digest() for r in new.frames.rows) or not set(old.frames.retired)<=set(new.frames.retired) or not set(old.owner.retired)<=set(new.owner.retired) or replace(old.owner,retired=new.owner.retired)!=new.owner or old.pins==new.pins:
            raise ValueError('non-monotone source update')
        # Stage a fresh owner so failed requalification is atomic.
        stage=ActiveCueMemory(new,self._encode,self._encoder_pin,namespace=self._namespace)
        for o in self._observations:
            r=admit(new,o.request,o.current_groups,o.transcript_groups,min_participants=o.min_participants,**stage._kw())
            if r is not None:stage.acquire(r,o.request,o.current_groups,o.transcript_groups,expected=stage.pin(),min_participants=o.min_participants)
        self._authority=new;self._observations=stage._observations;self._generation+=1
        return self.pin()
