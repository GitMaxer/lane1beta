"""One fixed 8-tick current positive physical receipt; append chart carrier.
No source code lookup in measured path, no new learning or default."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import math
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y464.append_chart import transmit as lexical
from experiments.knowledge_core_unification.yellow.y466.capture import literal_key
from experiments.knowledge_core_unification.yellow.y478.support_lane import build,coords,admit
from experiments.knowledge_core_unification.yellow.y479.carrier import collect as collect8,JointRefusal as Refusal8
from experiments.knowledge_core_unification.yellow.y476.carrier import collect as collect24,JointRefusal as Refusal24
from experiments.knowledge_core_unification.yellow.y476.joint import prepare_joint as prepare24
from experiments.knowledge_core_unification.yellow.y470.carrier import first_three
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan as full_plan
from experiments.knowledge_core_unification.yellow.y456.lane import admit as full_admit
JointRefusal=(Refusal8,Refusal24)
from experiments.knowledge_core_unification.yellow.y479.joint import prepare_joint,serial
from experiments.knowledge_core_unification.yellow.y497.typed_bridge import transmit as measured,protect_history,field_receipt
from .fixture import swap_values
from experiments.knowledge_core_unification.yellow.y475.joint_dose import verify_base,mass,rational

MODES=('extra_lexical','carrier_lexical','measured','mask_only','amplitude_swap','neutral','sham')

def codecs_for(core):
 trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
 return trees,tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))

def anchor(core,q,m,codecs,horizon=8):
 lg=[];st=state_hash(core);rp=rng_pin();t=clocks(core)
 with core.evaluation_context():(collect8 if horizon==8 else collect24)(core,q,m,codecs,lg)
 assert state_hash(core)==st and rng_pin()==rp and clocks(core)==t
 return lg[0]

def prepare(core,q,m,trees,codecs,ar,horizon=8):
 if horizon==24:
  op=first_three(ar['run']['frames']);route=full_plan(codecs,op,support_version='Y470-first3-own-zone-fixed24',method='facet',min_active_facets=4);j=prepare24(route,q,m,ar['run']);return route,j
 op=opportunities(ar['run']['frames']);support=coords(q,m);mask=np.zeros_like(op)
 for z,positive in enumerate(support):
  needed=math.ceil(len(positive)/codecs[z].k);idx=np.flatnonzero(op[:,z].any(1))[:needed];mask[idx,z]=op[idx,z]
 route=build(q,m,trees,mask);j=prepare_joint(route,q,m,trees,ar['run']);return route,j

def map_info(r):
 if not hasattr(r,'temporal'):return dict(scope='full_declared_facet_24',map_sha=r.map_sha,assignments=r.assignments,opportunities=r.opportunities)
 return dict(map_sha=r.map_sha,positive=r.positive,declared_structural_zeros=256-sum(map(len,r.positive)),zones=r.zones,edges=r.edges,assignments=r.temporal.assignments,opportunities=r.temporal.opportunities)

def audited_receipt(core,q,m,trees,route,joint,lg,mode,horizon=8):
 if lg['status']!='complete' or not lg['exact_realized']:raise ValueError('incomplete exact carrier')
 run=lg['run'];ix=1 if mode=='sham' else 0
 for z,rows in enumerate(run['rows']):
  for i,r in enumerate(rows):
   d=unpack(r['delivered']).reshape(-1);e=unpack(r['realized']).reshape(-1);assert np.array_equal(d,e) and np.array_equal(d,joint['outputs'][('measured' if mode=='amplitude_swap' else mode) if horizon==8 else ('event' if mode in ('measured','mask_only','amplitude_swap') else mode)][z][i])
   if np.any(d):verify_base(unpack(r['raw_input']),d,joint['slots'][z][i]['meta'],ix)
 pin=PacketPin.capture(q,m);rec=admit(route,q,m,trees,pin,run,max_error=1e-4) if horizon==8 else full_admit(route,trees,q,m,pin,run,max_error=1e-4);from dataclasses import asdict
 r=asdict(rec);r['values']=None if rec.values is None else rec.values.hex();assert r==lg['receipt'];return rec

def history_read(core,lex,chart,bridge,m,q,horizon=8):
 st=state_hash(core);rp=rng_pin();tick=clocks(core);result=dict(status='pending',scope='actual source-owned A physical read before B observed/registered')
 try:
  trees,codecs=codecs_for(core);ar=anchor(core,q,m,codecs,horizon);result['anchor']=ar
  route,j=prepare(core,q,m,trees,codecs,ar,horizon);result['support_plan']=map_info(route);result['joint_plan']=serial(j)
  if not j['feasible']:result.update(status='dose_preflight_refused');return None,result
  lg=[]
  try:
   with core.evaluation_context():rec,_=(collect8 if horizon==8 else collect24)(core,q,m,route.temporal.codecs if horizon==8 else route.codecs,lg,mapping=route,prepared=j,mode='measured' if horizon==8 else 'event')
  except JointRefusal as ex:result.update(status='actual_dose_refused',carrier=lg,reason=str(ex));return None,result
  result['carrier']=lg;rec2=audited_receipt(core,q,m,trees,route,j,lg[0],'measured',horizon);assert rec==rec2
  if rec.status not in ('qualified_support_assisted','qualified_observation'):result.update(status='physical_support_refused');return None,result
  prot=protect_history(bridge,chart,core,lex,m,q,PacketPin.capture(q,m),rec);result.update(status='qualified_historical_numeric',protected_provenance=prot.provenance,protected_vector_sha=sha256(prot.vector).hexdigest(),protected_kind=prot.kind,bridge_sha=bridge.identity,source_pin=q.packet.source_pin,generation=m.generation);return prot,result
 except ValueError as ex:result.update(status='refused',reason=str(ex));return None,result
 finally:assert state_hash(core)==st and rng_pin()==rp and clocks(core)==tick

def swapped_control(bridge,chart,core,lex,m,q,pin,receipt,pole,reference):
 """Counterfactual only: authenticated actual source input, same state/dose,
 fixed involution of measured amplitudes. Not a current factual field claim."""
 r,scope,er,mask=field_receipt(bridge,chart,core,lex,m,q,pin,receipt);v=swap_values(r)
 if not np.array_equal(v>0,mask):raise ValueError('amplitude swap changed explicit support')
 u=chart.partition.project_context(pole);w=chart.partition.project_context(reference);un=float(np.linalg.norm(u));wn=float(np.linalg.norm(w))
 if min(un,wn)<=1e-8 or np.linalg.norm(u/un-w/wn)>1e-6:raise ValueError('unmatched native context')
 d=bridge.apply(v);n=float(np.linalg.norm(d))
 if n<=1e-8 or not np.isfinite(d).all():raise ValueError('degenerate swapped control direction')
 y=(math.sqrt(1-chart.alpha**2)*(u/un)+chart.alpha*d/n).astype(pole.dtype)
 return y,dict(status='counterfactual_amplitude_swap',scope=scope,control='amplitude_swap',source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,bridge_sha=bridge.identity,chart_sha=chart.map_sha,receipt_sha=receipt.native_sha,field_error=er,swap_field_l2=float(np.linalg.norm(v-r)),actual_source_latent=(chart.partition.source.T@y.astype('f8')).tolist())

@contextmanager
def enter(core,lex,session,q,bridge,trees,codecs,physical,joint,mode,carrier_log,transport_log,matched_reference=None,horizon=8):
 C=type(core);generate=C.pure_neural_generate_response;poles=C.compute_clause_attractor_poles;m=session['memory'];chart=session['chart'];pin=PacketPin.capture(q,m)
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  prompt=a[0] if a else kw.get('user_utterance');assert literal_key(core,lex,session,prompt)==q.address
  prepared=None if mode=='extra_lexical' else joint;rec,exact=(collect8 if horizon==8 else collect24)(core,q,m,codecs if prepared is None else (physical.temporal.codecs if horizon==8 else physical.codecs),carrier_log,mapping=physical,prepared=prepared,mode=('measured' if mode=='amplitude_swap' else mode) if horizon==8 else ('event' if mode in ('measured','mask_only','amplitude_swap') else mode))
  if prepared is not None:assert rec==audited_receipt(core,q,m,trees,physical,joint,carrier_log[-1],mode,horizon)
  @wraps(poles)
  def pw(self,prompt,*args,**kwargs):
   p=poles(self,prompt,*args,**kwargs)
   if self is not core:return p
   if len(p)!=1:raise ValueError('typed path requires one native context pole')
   stock=p[0];y=stock;meta=None;reason=None
   if mode in ('extra_lexical','carrier_lexical'):
    v,meta=lexical(chart,core,lex,m,prompt,q.address,stock.detach().cpu().numpy());y=torch.from_numpy(v.copy()).to(stock)
   elif mode=='amplitude_swap' and rec is not None and rec.status in ('qualified_support_assisted','qualified_observation') and exact and matched_reference is not None:
    try:v,meta=swapped_control(bridge,chart,core,lex,m,q,pin,rec,stock.detach().cpu().numpy(),matched_reference);y=torch.from_numpy(v.copy()).to(stock)
    except ValueError as ex:reason=str(ex)
   elif mode in ('measured','mask_only','neutral') and rec is not None and rec.status in ('qualified_support_assisted','qualified_observation') and exact and matched_reference is not None:
    try:v,meta=measured(bridge,chart,core,lex,m,q,pin,rec,stock.detach().cpu().numpy(),matched_reference,control=mode);y=torch.from_numpy(v.copy()).to(stock)
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='same_dose_sham_no_factual_transport'
   else:reason='incomplete_current_positive_support_or_reference'
   transport_log.append(dict(mode=mode,stock_pole=packed(stock),actual_pole=packed(y),meta=meta,reason=reason));return [y]
  with scoped(C,'compute_clause_attractor_poles',pw):return generate(self,*a,**dict(kw,query_preparation_mode='native'))
 with scoped(C,'pure_neural_generate_response',gw):yield
