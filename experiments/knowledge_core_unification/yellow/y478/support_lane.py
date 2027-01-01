"""Experimental support-assisted g: only CURRENT source-qualified positive
coordinates consume actual branch slots. Exact omitted zeros come from the
independently verified support declaration, never described as physical reads.
No runtime write or ordinary full physical Receipt released.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,schedule as base_schedule,PacketPin
from experiments.knowledge_core_unification.yellow.y456.lane import admit as physical_admit
from experiments.knowledge_core_unification.yellow.y437.audit import unpack
from experiments.knowledge_core_unification.yellow.y467.bridge import Bridge

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def coords(q,m):
 p=q.validate(m);h=p.h().reshape(2,128);return tuple(tuple(map(int,np.flatnonzero(r>0))) for r in h)

@dataclass(frozen=True)
class SupportPlan:
 source_pin:str;field_sha:str;generation:str;positive:tuple;zero_mask_sha:str;zones:tuple;edges:tuple;temporal:object;map_sha:str
 def verify(self,q,m,trees):
  p=q.validate(m);c=coords(q,m);mask=p.h().reshape(2,128)>0
  if self.source_pin!=p.source_pin or self.field_sha!=p.h_sha or self.generation!=q.generation or self.positive!=c or self.zero_mask_sha!=sha256((~mask).tobytes()).hexdigest():raise ValueError('stale or changed declared support')
  self.temporal.verify_trees(trees)
  if self!=build(q,m,trees,np.asarray(self.temporal.opportunities)):raise ValueError('altered source-support route')

def build(q,m,trees,opportunities):
 if type(q) is not QualifiedPacket:raise ValueError('current qualified source required')
 p=q.validate(m);h=p.h();before=p.payload;c=coords(q,m);mask=h.reshape(2,128)>0
 if not all(c):raise ValueError('empty physical column not yet supported')
 # Geometry-only occupied zones; no newly invented physical edge.
 zones=tuple(sorted(set(int(i)//8 for i in np.flatnonzero(np.any(h>0,axis=1)))));edges=()
 codecs=tuple(BranchCodec.fit(t,z) for t,z in zip(trees,c,strict=True));mp=plan(codecs,opportunities,support_version='Y478-current-positive-coordinate-support',method='minimax')
 assert q.validate(m).payload==before
 zero=sha256((~mask).tobytes()).hexdigest();return SupportPlan(p.source_pin,p.h_sha,q.generation,c,zero,zones,edges,mp,_hash([p.source_pin,p.h_sha,q.generation,c,zero,zones,edges,mp.map_sha]))

def schedule(route,q,m,trees,pin,dose,*,mode='temporal'):
 route.verify(q,m,trees);return base_schedule(route.temporal,q,m,pin=pin,dose=dose,actual_opportunities=np.asarray(route.temporal.opportunities),mode=mode)

@dataclass(frozen=True)
class SupportObservation:
 status:str;reason:str;source_pin:str;field_sha:str;generation:str;route_sha:str;native_sha:str;positive:tuple;observed:int;assigned:int;declared_zero_count:int;zero_mask_sha:str;max_error:float|None;values:bytes|None

def admit(route,q,m,trees,pin,run,max_error=1e-4):
 route.verify(q,m,trees);p=q.validate(m);before=p.payload
 if any(not np.array_equal(unpack(r['delivered']).reshape(-1),unpack(r['realized']).reshape(-1)) for z in run['rows'] for r in z):raise ValueError('unequal actual physical delivery')
 a=physical_admit(route.temporal,trees,q,m,pin,run,max_error=max_error);total=sum(len(v) for v in route.positive);assert a.assigned_slots==a.required_positive==total
 # Internal physical evaluator reconstructs all assigned *positive* coordinates.
 # Structural zeros only, never issue a full-field physical Receipt externally.
 ok=a.status=='qualified_observation' and a.observed_positive==total
 if ok:
  v=np.frombuffer(a.values,dtype='<f8').reshape(2,128);mask=p.h().reshape(2,128)>0;assert np.all(v[~mask]==0) and np.isfinite(v).all()
 assert q.validate(m).payload==before
 return SupportObservation('qualified_support_assisted' if ok else 'refused',a.reason,p.source_pin,p.h_sha,q.generation,route.map_sha,a.native_sha,route.positive,a.observed_slots,total,256-total,route.zero_mask_sha,a.max_error,a.values if ok else None)

def transmit(bridge,pole,receipt,route,chart,lex,m,q,pin,reference,*,control='measured'):
 if type(route) is not SupportPlan or type(bridge) is not Bridge or type(receipt) is not SupportObservation or type(pin) is not PacketPin or control not in ('measured','mask_only','neutral'):raise ValueError('explicit support-assisted receipt/control required')
 bridge.verify(chart,lex,m);pin.verify(q,m);p=q.validate(m);mask=p.h().reshape(2,128)>0;total=int(mask.sum());before=p.payload
 if (route.source_pin,route.field_sha,route.generation,route.positive,route.zero_mask_sha)!=(p.source_pin,p.h_sha,q.generation,coords(q,m),sha256((~mask).tobytes()).hexdigest()) or route.map_sha!=_hash([route.source_pin,route.field_sha,route.generation,route.positive,route.zero_mask_sha,route.zones,route.edges,route.temporal.map_sha]):raise ValueError('invalid current support plan')
 if receipt.status!='qualified_support_assisted' or receipt.values is None or receipt.source_pin!=p.source_pin or receipt.field_sha!=p.h_sha or receipt.generation!=q.generation or receipt.route_sha!=route.map_sha or receipt.positive!=coords(q,m) or receipt.observed!=total or receipt.assigned!=total or receipt.declared_zero_count!=256-total or receipt.zero_mask_sha!=sha256((~mask).tobytes()).hexdigest():raise ValueError('incomplete or stale support-assisted read')
 v=np.frombuffer(receipt.values,'<f8');assert v.shape==(256,) and np.isfinite(v).all();er=float(np.max(abs(v-p.h().ravel())))
 if er>1e-4 or receipt.max_error is None or abs(er-receipt.max_error)>1e-12 or not np.all(v[~mask.ravel()]==0):raise ValueError('actual positive field verification failed')
 F,P,Q=bridge.matrices();r=v if control=='measured' else mask.ravel().astype(float);coef=P@r;d=Q@coef if control!='neutral' else Q@np.ones(len(bridge.names));n=float(np.linalg.norm(d));ctx,cn,delta=bridge.context(pole,reference)
 if n<=1e-8 or not np.isfinite(d).all():raise ValueError('degenerate control/chart direction')
 y=np.sqrt(.5)*ctx+np.sqrt(.5)*d/n;out=torch.from_numpy(y.copy()).to(pole);assert q.validate(m).payload==before
 return out,dict(control=control,status='support_assisted',physically_observed=total,declared_structural_zeros=256-total,field_error=er,receipt_sha=receipt.native_sha,route_sha=route.map_sha,coefficient=coef.tolist(),context_delta=delta)
