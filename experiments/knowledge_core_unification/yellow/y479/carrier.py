"""Fixed single source-free stock carrier window; exact preplanned joint dose, no base recalibration."""
from contextlib import ExitStack,contextmanager
from functools import wraps
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,state_hash,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y478.support_lane import admit,transmit as support_transmit
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y475.joint_dose import verify_base,digest,rational,mass
from experiments.knowledge_core_unification.yellow.y470.carrier import frame,context_delta
if __package__:
 from .joint import MODES
else:
 from joint import MODES

TICKS=8
ORDERS=(('Report the recorded observation.',),)
class JointRefusal(RuntimeError):pass

def planned_delta_receipt(d):
 # Diagnostic only: a planned native carrier delta is a NumPy FP32 row.
 # Preserve its exact bytes when the physical base/dose admission refuses.
 return packed(torch.from_numpy(np.ascontiguousarray(d).copy()))

def collect(core,q,m,codecs,log,*,order=ORDERS[0],mapping=None,prepared=None,mode=None):
 if tuple(order) not in ORDERS:raise ValueError('preregistered neutral order required')
 pin=PacketPin.capture(q,m);packet=q.validate(m);trees=[c.dendrite for c in core.moe_cortex.columns];rows=[[],[]];frames=[];adjust=[];tick=core.life.tick;start=clocks(core)
 if prepared is not None:
  if mode not in MODES or not prepared['feasible']:raise ValueError('admitted joint plan required')
  ds=prepared['outputs'][mode];scale=prepared['scales'][mode];arm=1 if mode=='sham' else 0
 else:ds=[np.zeros((TICKS,c.width),dtype='f4') for c in codecs];scale=1.
 def tickfn(*a,**kw):
  o=tick(*a,**kw);frames.extend(frame(f) for f in o.zone_event_frames);return o
 try:
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',tickfn))
   for z,t in enumerate(trees):
    c=codecs[z];orig=t.step;c.verify(t)
    def dsfn(*a,_z=z,_t=t,_c=c,_orig=orig,**kw):
     pin.verify(q,m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];d=ds[_z][i];info=dict(clock=clocks(core),column=_z,index=i,status='joint_exact' if prepared is not None else 'stock_zero')
     if prepared is not None and np.any(d):
      xx=x.detach().cpu().contiguous().numpy();slot=prepared['slots'][_z][i]
      try:verify_base(xx,d,slot['meta'],arm)
      except ValueError as ex:
       info.update(status='changed_actual_base_or_dose',reason=str(ex),actual_input=packed(x),planned_delta=planned_delta_receipt(d),expected_base_sha=slot['meta']['base_sha'][arm],actual_base_sha=digest(xx));adjust.append(info);raise JointRefusal(info['status'])
     delta=x.new_tensor(d);y=x+delta.reshape(x.shape)
     if not torch.equal(y-x,delta.reshape(x.shape)):info.update(status='nonexact_native_addition',actual_input=packed(x),planned_delta=planned_delta_receipt(d));adjust.append(info);raise JointRefusal(info['status'])
     adjust.append(info);r=dict(tick=clocks(core),index=i,raw_input=packed(x),delivered=packed(delta),realized=packed(y-x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),adjust_status=info)
     o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));r.update(branch_v=packed(_t.branch_v),branch=packed(_t._last_branch_act),plateau=int((_t.plateau>0).sum()),integrated=packed(o));rows[_z].append(r);return o
    st.enter_context(scoped(t,'step',dsfn))
   for prompt in order:
    before=clocks(core);ids=core.encode_text(prompt);h=core.compute_stimulus_vec64(ids);core._prepare_language_query(prompt,h,fast=False,hippocampal_learning_override=False)
    if clocks(core)!=(before[0]+8,before[1]+8):raise RuntimeError('neutral carrier changed fixed eight-tick window')
 except JointRefusal as ex:
  log.append(dict(status='joint_refused_before_slot_delivery',reason=str(ex),start=start,frames=frames,rows=rows,adjustments=adjust,physical_ticks=len(frames)));raise
 end=clocks(core)
 if end!=(start[0]+TICKS,start[1]+TICKS) or len(frames)!=TICKS or any(len(r)!=TICKS for r in rows):raise RuntimeError('incomplete fixed carrier window')
 run=dict(source=packet.source_pin,source_address=list(q.address),field_sha=packet.h_sha,scale=scale,frames=frames,rows=rows,physical_ticks=len(frames),complete=True)
 exact=True;rec=None;rd=None
 for z,rr in enumerate(rows):
  for i,r in enumerate(rr):
   c=unpack(r['delivered']).reshape(-1);d=unpack(r['realized']).reshape(-1);exact&=bool(np.array_equal(c,d) and (prepared is None or not np.any(c) and prepared['slots'][z][i] is None or rational(mass(c))==prepared['slots'][z][i]['meta']['common_mass']))
 if prepared is not None:
  rec=admit(mapping,q,m,trees,pin,run,max_error=1e-4);rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex()
 pin.verify(q,m);log.append(dict(status='complete',start=start,end=end,carrier_end_sha=state_hash(core),carrier_rng=rng_pin(),run=run,receipt=rd,exact_realized=bool(exact),physical_ticks=len(frames)))
 return rec,bool(exact)

@contextmanager
def enter(core,q,m,codecs,mapping,bridge,chart,lex,mode,original_reference,carrier_log,transport_log,*,order=ORDERS[0],prepared=None,matched_reference=None):
 C=type(core);generate=C.pure_neural_generate_response;poles=C.compute_clause_attractor_poles;pin=PacketPin.capture(q,m)
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  rec,exact=collect(core,q,m,codecs,carrier_log,order=order,mapping=mapping,prepared=prepared,mode=mode)
  @wraps(poles)
  def pw(self,prompt,*args,**kwargs):
   p=poles(self,prompt,*args,**kwargs)
   if self is not core:return p
   if len(p)!=1:transport_log.append(dict(status='refused_multipole'));return p
   stock=p[0];y=stock;meta=None;reason=None;delta=context_delta(bridge,stock,original_reference);pin.verify(q,m)
   if mode in ('extra_lexical','carrier_lexical'):y,meta=transmit(core,lex,chart,m,prompt,stock)
   elif mode in ('measured','mask_only','neutral') and rec is not None and rec.status=='qualified_support_assisted' and exact and matched_reference is not None:
    try:y,meta=support_transmit(bridge,stock,rec,mapping,chart,lex,m,q,pin,matched_reference,control=mode)
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='sham_no_factual_transport'
   else:reason='incomplete_current_event_receipt_or_unmatched_dose_or_reference'
   transport_log.append(dict(mode=mode,prompt=prompt,stock_pole=packed(stock),actual_pole=packed(y),original_context_delta=delta,native_poles=list(core.last_selected_ca3_pole_indices),meta=meta,reason=reason));return [y]
  with scoped(C,'compute_clause_attractor_poles',pw):return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield
