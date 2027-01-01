"""Actual stock slow prep → measured field continuous chart, same sealed decoder.
Native raw full-vocab evaluator observes real output. No extra prep ticks.
"""
from contextlib import contextmanager,ExitStack
from functools import wraps
from fractions import Fraction
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import schedule,PacketPin
from experiments.knowledge_core_unification.yellow.y438.dose import quantize
from experiments.knowledge_core_unification.yellow.y440.exact import torch_adjust
from experiments.knowledge_core_unification.yellow.y456.lane import admit
from experiments.knowledge_core_unification.yellow.y458.chart import transmit
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack

def total(a):return sum(Fraction(float(v)) for v in a.ravel())
class DoseRefusal(RuntimeError):pass

def plans(mapping,q,m):
    out={};pin=PacketPin.capture(q,m)
    for mode in ('event','neutral','sham'):
        raw,s=schedule(mapping,q,m,pin=pin,dose=.9,actual_opportunities=np.asarray(mapping.opportunities),mode='sham' if mode=='sham' else 'temporal');ds=[quantize(v.astype('f4'))[0] for v in raw];mass=tuple(tuple(total(r) for r in d) for d in ds);out[mode]=(ds,s,mass)
    if len({v[2] for v in out.values()})!=1:raise ValueError('configured per-zone/per-slot dose mismatch')
    return out

def frame(f):
 ch=f.chemistry
 if ch is None or ch.tick_id!=f.tick_id:raise RuntimeError('missing current frame chemistry')
 return dict(tick=int(f.tick_id),active=list(map(int,f.active_zone_ids)),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),source=packed(f.mesh_final_source),chem=dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()}),zone_state=packed(ch.zone_state))

@contextmanager
def enter(core,q,m,mapping,bridge,chart,lex,mode,reference,log,prepared=None):
 C=type(core);original=C._prepare_language_query;trees=[c.dendrite for c in core.moe_cortex.columns];pin=PacketPin.capture(q,m);packet=q.validate(m)
 if mode!='postlex':
  if prepared is None:raise ValueError('preregister matched dose plan required')
  ds,scale,mass=prepared
 @wraps(original)
 def prep(self,prompt,qr,*args,**kwargs):
  if self is not core:return original(self,prompt,qr,*args,**kwargs)
  if kwargs.get('query_preparation_mode','native')!='native':raise ValueError('unexpected preparation mode')
  pin.verify(q,m);start=clocks(core);rows=[[],[]];frames=[];adjust=[];tick=core.life.tick
  def tickfn(*a,**kw):
   o=tick(*a,**kw);frames.extend(frame(f) for f in o.zone_event_frames);return o
  try:
   with ExitStack() as st:
    st.enter_context(scoped(core.life,'tick',tickfn))
    if mode!='postlex':
     for z,t in enumerate(trees):
      c=mapping.codecs[z];orig=t.step;c.verify(t)
      def dsfn(*a,_z=z,_t=t,_c=c,_orig=orig,**kw):
       pin.verify(q,m);_c.verify(_t);i=len(rows[_z]);x=a[0] if a else kw['x_in'];d=x.new_tensor(ds[_z][i]) if i<len(ds[_z]) else torch.zeros_like(x[0]);delta,info=torch_adjust(x,d);info=dict(info,clock=clocks(core));adjust.append(info)
       if info['status']!='exact':info.update(actual_input=packed(x),requested_delta=packed(d));raise DoseRefusal(info['status'])
       y=x+delta.reshape(x.shape)
       if not torch.equal(y-x,delta.reshape(x.shape)):raise DoseRefusal('nonexact_native_addition')
       r=dict(tick=clocks(core),index=i,raw_input=packed(x),delivered=packed(delta),realized=packed(y-x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),adjust_status=info)
       o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));r.update(branch_v=packed(_t.branch_v),branch=packed(_t._last_branch_act),plateau=int((_t.plateau>0).sum()),integrated=packed(o));rows[_z].append(r);return o
      st.enter_context(scoped(t,'step',dsfn))
    kw=dict(kwargs,fast=False);native,poles,first=original(self,prompt,qr,*args,**kw)
  except DoseRefusal as ex:
   log.append(dict(mode=mode,prompt=prompt,status='dose_refused_before_slot_delivery',reason=str(ex),start=start,frames=frames,rows=rows,adjustments=adjust,physical_ticks=len(frames)));raise
  end=clocks(core)
  if end!=(start[0]+len(frames),start[1]+len(frames)) or len(frames)!=8:raise RuntimeError('actual fixed slow prep clock mismatch')
  result=native;meta=None;reason=None;rd=None;run=None;exact=True
  if len(poles)!=1:reason='multipole_refused'
  if mode=='postlex' and reason is None:
   try:
    _,cn,cd=bridge.context(native,reference);result,meta=transmit(core,lex,chart,m,prompt,native);meta.update(context_delta=cd,context_norm_ref=cn)
   except ValueError as ex:reason=str(ex)
  elif mode!='postlex':
   run=dict(source=packet.source_pin,source_address=list(q.address),field_sha=packet.h_sha,scale=scale,frames=frames,rows=rows,physical_ticks=len(frames),complete=all(len(rr)==8 for rr in rows))
   exact=bool(run['complete'] and all(np.array_equal(unpack(r['delivered']).reshape(-1),unpack(r['realized']).reshape(-1)) and total(unpack(r['realized']))==mass[z][i] for z,rr in enumerate(rows) for i,r in enumerate(rr)))
   rec=admit(mapping,trees,q,m,pin,run);rd=asdict(rec);rd['values']=None if rec.values is None else rec.values.hex()
   if mode in ('event','neutral') and reason is None and rec.status=='qualified_observation' and exact:
    try:result,meta=bridge.transmit(native,rec,chart,lex,m,q,pin,reference,neutral=mode=='neutral')
    except ValueError as ex:reason=str(ex)
   elif mode=='sham':reason='sham_no_factual_transport'
   elif reason is None:reason=rec.reason if rec.status!='qualified_observation' else 'actual_dose_unmatched'
  pin.verify(q,m)
  log.append(dict(mode=mode,prompt=prompt,status='complete',reason=reason,start=start,end=end,stock_q=packed(native),actual_q=packed(result),native_poles=list(self.last_selected_ca3_pole_indices),receipt=rd,exact_realized=exact,transport=meta,run=run,physical_ticks=len(frames),frames=frames if mode=='postlex' else None,actual_mass=[list(map(str,v)) for v in mass] if mode!='postlex' else None))
  return result,poles,first
 with scoped(C,'_prepare_language_query',prep):yield
