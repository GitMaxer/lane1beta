"""Current qualified physical observation -> append-only typed lexical chart.
Continuous measured field through immutable rank-one factors; source identity
used only to independently verify receipt, never to select a chart vector.
No native write, no current-frame fabrication, no direct token/answer route.
"""
from hashlib import sha256
import math
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y464.append_chart import AppendChart,requalify
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y478.support_lane import SupportObservation
from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation
from experiments.knowledge_core_unification.yellow.y495.append_bridge import AppendBridge,Protected,prefix

def _pin(x):return isinstance(x,str) and len(x)==64 and all(v in '0123456789abcdef' for v in x)

def field_receipt(bridge,chart,core,lex,memory,q,pin,receipt):
 if type(bridge) is not AppendBridge or bridge.identity!=bridge.digest() or type(chart) is not AppendChart or bridge.owner_ref is not chart.owner_ref or bridge.owner_ref is not memory.owner or bridge.generation!=memory.generation or bridge.chart_sha!=chart.map_sha or bridge.entries!=prefix(chart) or requalify(chart,core,lex,memory)!=chart:raise ValueError('stale or foreign current append bridge')
 if type(pin) is not PacketPin:raise ValueError('independent typed source packet pin required')
 pin.verify(q,memory);p=q.validate(memory);entry=chart.entry(q.address)
 if entry.qualified!=q:raise ValueError('current exact typed chart source mismatch')
 h=p.h().ravel();mask=h>0;n=int(mask.sum());known='full_physical'
 if type(receipt) is Receipt:
  if receipt.status!='qualified_observation' or receipt.packet_sha!=p.h_sha or receipt.observed_slots!=receipt.assigned_slots or receipt.observed_positive!=n or receipt.required_positive!=n:raise ValueError('incomplete full-current physical field')
 elif type(receipt) in (SupportObservation,OnlineSupportObservation):
  known='support_assisted';z=sha256((~mask.reshape(2,128)).tobytes()).hexdigest()
  if type(receipt) is SupportObservation and receipt.positive!=tuple(tuple(map(int,np.flatnonzero(z))) for z in mask.reshape(2,128)):raise ValueError('changed explicit physical positive support')
  if receipt.status!=('qualified_support_assisted' if type(receipt) is SupportObservation else 'qualified_online_support') or receipt.field_sha!=p.h_sha or receipt.observed!=n or receipt.assigned!=n or (receipt.declared_zero_count if type(receipt) is SupportObservation else receipt.declared_structural_zeros)!=256-n or receipt.zero_mask_sha!=z:raise ValueError('incomplete current support-assisted receipt')
 else:raise ValueError('explicit audited physical receipt type required')
 if receipt.source_pin!=p.source_pin or receipt.generation!=memory.generation or receipt.values is None or not _pin(receipt.native_sha) or receipt.max_error is None or not math.isfinite(receipt.max_error) or receipt.max_error>1e-4:raise ValueError('invalid current physical receipt authority')
 r=np.frombuffer(receipt.values,'<f8');assert r.shape==(256,) and np.isfinite(r).all();er=float(np.max(abs(r-h)))
 if abs(er-receipt.max_error)>1e-12 or er>1e-4 or known=='support_assisted' and np.any(r[~mask]!=0):raise ValueError('actual measured values/current support mismatch')
 pin.verify(q,memory);return r,known,er,mask

def protect_history(bridge,chart,core,lex,memory,q,pin,receipt):
 """An actually qualified current read may later constrain append math. It is
 never promoted to a new current receipt after source generation changes.
 Independent raw native receipt audit is the caller's prerequisite."""
 r,kind,er,mask=field_receipt(bridge,chart,core,lex,memory,q,pin,receipt);return Protected.capture(r,sha256((receipt.native_sha+q.packet.source_pin+q.generation+chart.map_sha+kind).encode()).hexdigest(),'detached_observed_numeric')

def transmit(bridge,chart,core,lex,memory,q,pin,receipt,pole,reference,*,control='measured'):
 if control not in ('measured','mask_only','neutral'):raise ValueError('explicit field/control')
 h_before=q.validate(memory).payload;r,scope,er,mask=field_receipt(bridge,chart,core,lex,memory,q,pin,receipt)
 x=np.asarray(pole);ref=np.asarray(reference);assert x.shape==ref.shape==(64,) and x.dtype in (np.float32,np.float64) and np.isfinite(x).all() and np.isfinite(ref).all();u=chart.partition.project_context(x);v=chart.partition.project_context(ref);un=float(np.linalg.norm(u));vn=float(np.linalg.norm(v))
 if min(un,vn)<=1e-8:raise ValueError('degenerate fixed context complement')
 ctx_delta=float(np.linalg.norm(u/un-v/vn))
 if ctx_delta>1e-6:raise ValueError('current context differs from independently learned chart reference')
 if control=='neutral':d=sum((e.vector() for e in chart.entries),np.zeros(64,float))
 elif control=='mask_only':d=bridge.apply(mask.astype(float))
 else:d=bridge.apply(r)
 norm=float(np.linalg.norm(d));B=chart.partition.source;C=chart.partition.context
 if not math.isfinite(norm) or norm<=1e-8 or np.max(abs(C.T@d))>1.e-8:raise ValueError('invalid continuous source direction')
 y=(math.sqrt(1-chart.alpha**2)*(u/un)+chart.alpha*d/norm).astype(x.dtype);pin.verify(q,memory);assert q.validate(memory).payload==h_before
 return y,dict(status='typed_physical_bridge',scope=scope,control=control,source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,bridge_sha=bridge.identity,chart_sha=chart.map_sha,receipt_sha=receipt.native_sha,field_error=er,context_delta=ctx_delta,actual_source_latent=(B.T@y.astype('f8')).tolist(),physical_positive=int(mask.sum()),declared_structural_zeros=int((~mask).sum()) if scope=='support_assisted' else 0)
