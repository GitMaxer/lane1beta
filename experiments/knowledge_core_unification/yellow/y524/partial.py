"""Partial physical support closure under per-facet simplex conservation.
Only measured current positive coordinates and source-owned support are used
to reconstruct. At most one missing positive pole per facet; ordinal levels
are independent and never inferred. Detached/archive math, not authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin

@dataclass(frozen=True)
class Result:
 status:str;reason:str;measured:tuple;derived:tuple;projected:tuple;zeros:tuple;unresolved:tuple;max_correction:float|None;max_field_error:float|None;values:bytes|None

def close(q,m,pin,observed_positions,measured_values,*,tolerance=1e-4,scope='archive'):
 if type(q) is not QualifiedPacket or type(pin) is not PacketPin or scope not in ('archive','synthetic_fixture','current_conditioned') or not math.isfinite(tolerance) or not 0<tolerance<=1e-4:raise ValueError('explicit current source and bound')
 pin.verify(q,m);packet=q.validate(m);before=packet.payload;h=packet.h().ravel();mask=h>0
 if h.shape!=(256,) or np.any(h<0) or not np.isfinite(h).all():raise ValueError('valid current structured field')
 pos=tuple(observed_positions);v=np.asarray(measured_values,dtype='f8')
 if pos!=tuple(sorted(set(pos))) or any(type(i) is not int or not 0<=i<256 or not mask[i] for i in pos) or v.shape!=(len(pos),) or not np.isfinite(v).all() or np.any(v<=0):raise ValueError('unique actual measured positive support')
 zeros=tuple(np.flatnonzero(~mask).tolist());observed=set(pos);out=np.zeros(256,dtype='<f8');out[list(pos)]=v;derived=[];projected=[];unresolved=[];maxcorr=0.
 if not pos: return Result('refused','no_actual_positive_observation',pos,(),(),zeros,tuple(np.flatnonzero(mask).tolist()),None,None,None)
 for i in range(64):
  p0=4*i;idx=[p0+j for j in range(3) if mask[p0+j]];ordinal=p0+3
  if mask[ordinal] and ordinal not in observed:unresolved.append(ordinal)
  if not idx:continue
  if abs(float(h[idx].sum())-1)>1e-8:raise ValueError('source facet not simplex')
  missing=[j for j in idx if j not in observed]
  if len(missing)>1:unresolved.extend(missing);continue
  if missing:
   j=missing[0];u=1.-float(sum(out[k] for k in idx if k!=j))
   if not math.isfinite(u) or u<=0 or u>1:unresolved.append(j);continue
   out[j]=u;derived.append(j)
  else:
   # Exact affine least-squares projection onto sum=1 in actual measured
   # support; refuse rather than clip negative/zero or silently repair more
   # than strict field tolerance. Measured values remain provenance, not
   # claimed bitwise unmodified reconstructed fields.
   correction=(1.-float(sum(out[j] for j in idx)))/len(idx);mx=abs(correction);maxcorr=max(maxcorr,mx)
   if mx>tolerance or any(out[j]+correction<=0 or out[j]+correction>1 for j in idx):
    unresolved.extend(idx);continue
   for j in idx:
    out[j]+=correction
    if correction!=0:projected.append(j)
 assert q.validate(m).payload==before
 if unresolved:return Result('refused','insufficient_independent_measurements',pos,tuple(derived),tuple(projected),zeros,tuple(sorted(set(unresolved))),maxcorr,None,None)
 err=float(np.max(np.abs(out-h)))
 if err>tolerance:return Result('refused','physical_integrity_failure',pos,tuple(derived),tuple(projected),zeros,(),maxcorr,err,None)
 return Result(scope,'independent_measurements_plus_simplex_constraints',pos,tuple(derived),tuple(projected),zeros,(),maxcorr,err,out.tobytes())
