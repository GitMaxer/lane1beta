"""Archived canonical measured-field custody; no current native receipt authority."""
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y485.online import digest
def pin(x):
 return isinstance(x,str) and len(x)==64 and all(v in '0123456789abcdef' for v in x)
def sha(x):return sha256(x).hexdigest()
@dataclass(frozen=True)
class ArchiveCanonical:
 owner:str
 generation:str
 epoch:int
 address_sha:str
 source_pin:str
 h_sha:str
 h_payload_sha:str
 ledger_seal:str
 ledger_chain:str
 native_raw_sha:str
 native_audit_sha:str
 measured_sha:str
 zero_mask_sha:str
 observed_positive:int
 declared_zero_count:int
 max_error:float
 start_tick:int
 next_tick:int
 spent:tuple
 budget:tuple
 values:bytes
 seal:str=''
 physical_authority:bool=False
 current_authority:bool=False
 def material(self):
    a=asdict(self);a.pop('seal');a.pop('values');return a
 def summary(self):
    return dict(**self.material(),seal=self.seal,status='archived_canonical_numeric_only')
 def to_online(self,*args,**kwargs):
    raise ValueError('archived measured field must not issue current physical readout authority')
 def verified_values(self,q,m):
    if type(q) is not QualifiedPacket:raise ValueError('typed current source required')
    p=q.validate(m);h=p.h().ravel();mask=h>0
    if type(self) is not ArchiveCanonical or self.physical_authority is not False or self.current_authority is not False or self.seal!=digest(self.material()) or (self.owner,self.generation,self.epoch,self.address_sha,self.source_pin,self.h_sha,self.h_payload_sha)!=(q.owner,q.generation,q.epoch,digest(q.address),p.source_pin,p.h_sha,sha(p.payload)):
        raise ValueError('foreign or changed archived typed source custody')
    if not all(pin(v) for v in (self.ledger_seal,self.ledger_chain,self.native_raw_sha,self.native_audit_sha,self.measured_sha,self.zero_mask_sha)) or self.start_tick>=self.next_tick or len(self.values)!=256*8 or sha(self.values)!=self.measured_sha:raise ValueError('archived physical pin or measured payload invalid')
    v=np.frombuffer(self.values,'<f8')
    if len(mask)!=256 or self.observed_positive!=int(mask.sum()) or self.declared_zero_count!=int((~mask).sum()) or self.zero_mask_sha!=sha((~mask).tobytes()) or np.any(v[~mask]!=0) or not np.isfinite(v).all() or np.any(v[mask]<=0):raise ValueError('archived positive support/declared structural zero mismatch')
    er=float(np.max(abs(v-h)))
    if not math.isfinite(self.max_error) or er>1e-4 or abs(er-self.max_error)>1e-12:raise ValueError('archived measured inverse error')
    return v
def _from_replayed_ledger(q,m,l,raw_sha,audit_sha):
    """Internal archive-only constructor after independent raw audit and exact ledger replay.
    Never elevates the detached ledger or archival transcript to current authority."""
    p=q.validate(m);v,seen=validate(q,m,l);h=p.h()
    if h.size!=256 or not np.array_equal(seen,h>0):raise ValueError('incomplete actual measured positive support')
    er=float(np.max(abs(v-h)))
    if er>1e-4 or not pin(raw_sha) or not pin(audit_sha):raise ValueError('raw replay/physical error qualification refused')
    payload=np.asarray(v,dtype='<f8').ravel().tobytes()
    a=ArchiveCanonical(q.owner,q.generation,q.epoch,digest(q.address),p.source_pin,p.h_sha,sha(p.payload),l.seal,l.chain,raw_sha,audit_sha,sha(payload),sha((~(h.ravel()>0)).tobytes()),int(seen.sum()),int((h<=0).sum()),er,l.start_tick,l.next_tick,l.spent,l.budget,payload)
    a=replace(a,seal=digest(a.material()));a.verified_values(q,m);return a
