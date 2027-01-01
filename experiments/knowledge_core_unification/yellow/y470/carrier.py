"""Fixed 3×8 neutral stock carrier windows before original native fast preparation.
Actual measured field only, no target stop/extra slots, no native learning.
"""
from contextlib import ExitStack,contextmanager
from functools import wraps
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,state_hash,rng_pin
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y440.exact import torch_adjust
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y456.lane import admit
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y467.adapter import frame,total,DoseRefusal

NEUTRAL_PROMPT='Report the recorded observation.'
WINDOWS=3
TICKS=24


def first_three(frames,k=7):
 """Preregistered first three current same-column slots independently each col."""
 if len(frames)!=TICKS:raise ValueError('fixed 24 host-tick anchor required')
 actual=opportunities(frames,k);mask=np.zeros_like(actual)
 for z in range(2):
  ii=np.flatnonzero(actual[:,z,:].any(1))[:3]
  if len(ii)<3 or int(actual[ii,z,:].sum())<16:raise ValueError('insufficient actual own-column event capacity')
  mask[ii,z,:]=actual[ii,z,:]
 return mask


def collect(core,q,m,codecs,log,*,mapping=None,prepared=None):
 """Execute fixed 24 real stock host ticks, optionally exact branch sidecar.
 The caller owns evaluation rollback. These ticks persist into main generation.
 """
 pin=PacketPin.capture(q,m);packet=q.validate(m);trees=[c.dendrite for c in core.moe_cortex.columns];rows=[[],[]];frames=[];adjust=[];tick=core.life.tick;start=clocks(core)
 if prepared is not None:ds,scale,mass=prepared
 else:ds=[np.zeros((TICKS,c.width),dtype='f4') for c in codecs];scale=1.;mass=None
 if any(d.shape!=(TICKS,c.width) for d,c in zip(ds,codecs)):raise ValueError('carrier schedule horizon')
 def tickfn(*a,**kw):
  o=tick(*a,**kw);frames.extend(frame(f) for f in o.zone_event_frames);return o
 try:
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',tickfn))
   for z,t in enumerate(trees):
    c=codecs[z];orig=t.step;c.verify(t)
    def dsfn(*a,_z=z,_t=t,_c=c,_orig=orig,**kw):
     pin.verify(q,m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];d=x.new_tensor(ds[_z][i]);delta,info=torch_adjust(x,d);info=dict(info,clock=clocks(core));adjust.append(info)
     if info['status']!='exact':info.update(actual_input=packed(x),requested_delta=packed(d));raise DoseRefusal(info['status'])
     y=x+delta.reshape(x.shape)
     if not torch.equal(y-x,delta.reshape(x.shape)):raise DoseRefusal('nonexact_native_addition')
     r=dict(tick=clocks(core),index=i,raw_input=packed(x),delivered=packed(delta),realized=packed(y-x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),adjust_status=info)
     o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));r.update(branch_v=packed(_t.branch_v),branch=packed(_t._last_branch_act),plateau=int((_t.plateau>0).sum()),integrated=packed(o));rows[_z].append(r);return o
    st.enter_context(scoped(t,'step',dsfn))
   for i in range(WINDOWS):
    before=clocks(core);ids=core.encode_text(NEUTRAL_PROMPT);h=core.compute_stimulus_vec64(ids)
    core._prepare_language_query(NEUTRAL_PROMPT,h,fast=False,hippocampal_learning_override=False)
    after=clocks(core)
    if after!=(before[0]+8,before[1]+8):raise RuntimeError('neutral carrier changed fixed eight-tick window')
 except DoseRefusal as ex:
  log.append(dict(status='dose_refused_before_slot_delivery',reason=str(ex),start=start,frames=frames,rows=rows,adjustments=adjust,physical_ticks=len(frames)));raise
 end=clocks(core)
 if end!=(start[0]+TICKS,start[1]+TICKS) or len(frames)!=TICKS or any(len(r)!=TICKS for r in rows):raise RuntimeError('incomplete fixed carrier window')
 run=dict(source=packet.source_pin,source_address=list(q.address),field_sha=packet.h_sha,scale=scale,frames=frames,rows=rows,physical_ticks=len(frames),complete=True)
 exact=all(np.array_equal(unpack(r['delivered']).reshape(-1),unpack(r['realized']).reshape(-1)) and (mass is None or total(unpack(r['realized']))==mass[z][i]) for z,rr in enumerate(rows) for i,r in enumerate(rr));rec=None;rd=None
 if prepared is not None:
  rec=admit(mapping,trees,q,m,pin,run);rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex()
 pin.verify(q,m);log.append(dict(status='complete',start=start,end=end,carrier_end_sha=state_hash(core),carrier_rng=rng_pin(),run=run,receipt=rd,exact_realized=exact,actual_mass=[list(map(str,v)) for v in mass] if mass is not None else None,physical_ticks=len(frames)))
 return rec,exact


def context_delta(bridge,pole,reference):
 Q=bridge.matrices()[2];x=pole.detach().cpu().double().numpy();r=np.asarray(reference,float);u=x-Q@(Q.T@x);v=r-Q@(Q.T@r);un=np.linalg.norm(u);vn=np.linalg.norm(v)
 return float(np.linalg.norm(u/un-v/vn)) if min(un,vn)>1e-8 else None

@contextmanager
def enter(core,q,m,codecs,mapping,bridge,chart,lex,mode,original_reference,carrier_log,transport_log,*,prepared=None,matched_reference=None):
 C=type(core);generate=C.pure_neural_generate_response;poles=C.compute_clause_attractor_poles;pin=PacketPin.capture(q,m)
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  rec,exact=collect(core,q,m,codecs,carrier_log,mapping=mapping,prepared=prepared)
  @wraps(poles)
  def pw(self,prompt,*args,**kwargs):
   p=poles(self,prompt,*args,**kwargs)
   if self is not core:return p
   if len(p)!=1:transport_log.append(dict(status='refused_multipole'));return p
   stock=p[0];y=stock;meta=None;reason=None;delta=context_delta(bridge,stock,original_reference);pin.verify(q,m)
   if mode in ('extra_lexical','carrier_lexical'):
    y,meta=transmit(core,lex,chart,m,prompt,stock)
   elif mode in ('event','neutral') and rec is not None and rec.status=='qualified_observation' and exact and matched_reference is not None:
    try:y,meta=bridge.transmit(stock,rec,chart,lex,m,q,pin,matched_reference,neutral=mode=='neutral')
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='sham_no_factual_transport'
   else:reason='incomplete_current_event_receipt_or_unmatched_dose_or_reference'
   transport_log.append(dict(mode=mode,prompt=prompt,stock_pole=packed(stock),actual_pole=packed(y),original_context_delta=delta,native_poles=list(self.last_selected_ca3_pole_indices),meta=meta,reason=reason));return [y]
  with scoped(C,'compute_clause_attractor_poles',pw):return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield
