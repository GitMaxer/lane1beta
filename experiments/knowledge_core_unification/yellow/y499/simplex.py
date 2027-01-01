"""Constraint-assisted factual carrier: one supported simplex pole per active
facet derived from conserved sum, not a physical read. h remains immutable.
Explicit measured/derived/structural-zero provenance; no identity vote.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def bytes_sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

@dataclass(frozen=True)
class SimplexPlan:
 source_pin:str;field_sha:str;generation:str;measured:tuple;derived:tuple;zeros:tuple;drive_sha:str;identity:str
 def digest(self):return _hash([self.source_pin,self.field_sha,self.generation,self.measured,self.derived,self.zeros,self.drive_sha])

def build(q,m):
 if type(q) is not QualifiedPacket:raise ValueError('actual current qualified source')
 p=q.validate(m);h=p.h();before=p.payload;assert h.shape==(64,4) and np.isfinite(h).all() and (h>=0).all()
 mask=h.ravel()>0;omitted=[]
 for facet,row in enumerate(h):
  if not np.any(row):continue
  pole=np.flatnonzero(row[:3]>0)
  if not len(pole) or abs(float(row[:3].sum())-1)>1e-8:raise ValueError('current HKB simplex constraint not qualified')
  # Deterministic support-only index. No magnitude/rank/answer used.
  j=int(pole[-1]);omitted.append((4*facet+j,tuple(4*facet+int(k) for k in pole if k!=j)))
 derived={i for i,_ in omitted};measured=tuple(i for i in np.flatnonzero(mask).tolist() if i not in derived);zeros=tuple(map(int,np.flatnonzero(~mask)))
 if not measured:raise ValueError('no continuously measured positive support; structural-only inference is not a physical route')
 drive=np.zeros(256,dtype=h.dtype);drive[list(measured)]=h.ravel()[list(measured)];assert q.validate(m).payload==before
 plan=SimplexPlan(p.source_pin,p.h_sha,q.generation,measured,tuple(omitted),zeros,bytes_sha(drive),'');from dataclasses import replace;return replace(plan,identity=plan.digest())

def transport(plan,q,m,pin):
 if type(plan) is not SimplexPlan or type(pin) is not PacketPin or plan!=build(q,m):raise ValueError('stale or changed current simplex route')
 pin.verify(q,m);p=q.validate(m);h=p.h().ravel();out=np.zeros(256,dtype=h.dtype);out[list(plan.measured)]=h[list(plan.measured)]
 if bytes_sha(out)!=plan.drive_sha:raise ValueError('transport field hash mismatch')
 return out.reshape(2,128)

@dataclass(frozen=True)
class Reconstruction:
 status:str;reason:str;source_pin:str;field_sha:str;generation:str;plan_sha:str;observed_positions:tuple;derived_positions:tuple;structural_zeros:tuple;physical_source_sha:str;max_error:float|None;values:bytes|None

def reconstruct(plan,q,m,pin,observed_positions,measured_values,*,physical_source_sha,scope='conditioned_observation',max_error=1e-4):
 """The caller must independently verify actual native event/current-dose and
 measured slot receipts. This function checks algebraic completeness only.
 The original h is never used to fill a missing/derived value; current h checks
 reconstruction integrity. Synthetic or archive studies remain labelled.
 """
 if scope not in ('conditioned_observation','archived_numeric_diagnostic','synthetic_fixture') or not isinstance(physical_source_sha,str) or len(physical_source_sha)!=64 or any(c not in '0123456789abcdef' for c in physical_source_sha):raise ValueError('explicit physical evidence pin/scope')
 if not math.isfinite(max_error) or not 0<max_error<=1e-4:raise ValueError('strict field inverse bound')
 _=transport(plan,q,m,pin);p=q.validate(m);before=p.payload;obs=tuple(observed_positions);v=np.asarray(measured_values,dtype='f8');derived=tuple(i for i,_ in plan.derived)
 def refused(reason,er=None):return Reconstruction('refused',reason,p.source_pin,p.h_sha,q.generation,plan.identity,obs,derived,plan.zeros,physical_source_sha,er,None)
 if obs!=plan.measured or v.shape!=(len(obs),) or not np.isfinite(v).all() or np.any(v<=0):return refused('missing_or_invalid_actual_measured_positive_support')
 out=np.zeros(256,dtype='<f8');out[list(obs)]=v
 for j,parents in plan.derived:
  # Each omitted positive pole computed from current *measured* siblings;
  # if none, field is categorical one-hot under declared support, not physical.
  s=1.-float(sum(out[k] for k in parents))
  if not math.isfinite(s) or s<=0 or s>1:return refused('derived_simplex_value_nonpositive_or_out_of_range')
  out[j]=s
 er=float(np.max(abs(out-p.h().ravel())));assert q.validate(m).payload==before
 if er>max_error:return refused('constraint_assisted_field_integrity_failure',er)
 status='qualified_constraint_assisted' if scope=='conditioned_observation' else scope
 return Reconstruction(status,'explicit_measured_plus_simplex_plus_structural_zero',p.source_pin,p.h_sha,q.generation,plan.identity,obs,derived,plan.zeros,physical_source_sha,er,out.tobytes())
