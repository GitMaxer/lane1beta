"""Experimental, explicit opt-in training-only local error adjunct harness.

No extra native synapse call, no spike/event creation, no threshold/mask edit,
no inference cue. Only existing _column_learn on one core's w_ff, position0.
The column writer precedes mesh pooling; local silence does NOT imply global
mesh silence. Bind the actual later frame, do not claim upstream gating on it.
"""
import contextlib,functools,hashlib
import torch
import ziwago.cortex.column as column_module
from .local_margin_rule import local_error_adjunct
from .margin_observer import digest
from .local_margin_match import calibrate,state_pin

@contextlib.contextmanager
def train_only_margin(core,arm):
 if arm not in ('stock','margin','sham'):raise ValueError('invalid native margin experiment arm')
 flat=type(core);c0=flat._language_token_components
 columns={id(c.pyr):(i,c)for i,c in enumerate(core.moe_cortex.columns)}
 synapses={id(c.w_ff):(i,c)for i,c in enumerate(core.moe_cortex.columns)}
 neuron_cls=type(core.moe_cortex.columns[0].pyr);n0=neuron_cls.step;w0=column_module._column_learn
 scope=None;capture={};seen=set();rows=[];tokens=[];serial=0
 @functools.wraps(n0)
 def step(self,*args,**kw):
  if scope is None or id(self)not in columns:return n0(self,*args,**kw)
  zid,col=columns[id(self)];tick=col._mod_ctx.get('clock_tick');assert type(tick)is int
  refractory=self.refr.detach().clone();out=n0(self,*args,**kw)
  k=(tick,zid);assert k not in capture
  down=getattr(self,'down_phase_mask',None)if getattr(self,'enable_elif_metabolic_gate',False)else None
  amp=kw.get('g_ampa',args[0]if args else None)
  assert isinstance(amp,torch.Tensor)
  capture[k]=dict(v=out.v_s_pre_reset.detach().clone(),theta=out.theta_eff.detach().clone(),refr=refractory,s=out.s.detach().clone(),down=None if down is None else down.detach().clone(),amp_sha=digest(amp),amp_positive=bool((amp>0).any()))
  return out
 @functools.wraps(w0)
 def writer(syn,error,pre,post,*args,**kw):
  if scope is None or id(syn)not in synapses:return w0(syn,error,pre,post,*args,**kw)
  zid,col=synapses[id(syn)];tick=col._mod_ctx.get('clock_tick');k=(tick,zid)
  assert k in capture and k not in seen;seen.add(k);r=capture[k]
  stamp=col._apical_credit_slot(tick);assert stamp is not None
  tr,stamp_tick,current=stamp;assert stamp_tick==tick and digest(pre)==digest(tr[0])and digest(post)==digest(tr[3])==digest(r['s'])
  gate=kw.get('transmission_gate');tg=tr[4]
  assert (gate is None)==(tg is None)
  if gate is not None:assert tuple(map(digest,gate))==tuple(map(digest,tg))
  f=kw.get('f_mod',args[0]if args else None);assert f is not None
  mod=float(f);assert core._require_life().training_active
  candidate=local_error_adjunct(r['v'],r['theta'],r['refr'],r['s'],down_mask=r['down'],arm='margin')
  sham=local_error_adjunct(r['v'],r['theta'],r['refr'],r['s'],down_mask=r['down'],arm='sham')
  assert torch.equal(torch.sort(candidate,dim=-1).values,torch.sort(sham,dim=-1).values)
  can_use=mod>0. and r['amp_positive'] and bool(pre.abs().any()) and bool(candidate.any())
  matched=None;expected=None
  if can_use:
   eligible=(r['refr']<=0)&(r['s']==0)&(r['theta']-r['v']>=0.)
   if r['down']is not None:eligible&=~r['down']
   cm,cs,matched=calibrate(syn,w0,error,pre,post,args,kw,candidate.to(error),eligible)
   extra=cm if arm=='margin' else cs if arm=='sham' else torch.zeros_like(error)
   expected=(matched['candidate_pin']if arm=='margin' else matched['sham_pin']if arm=='sham'else matched['baseline_pin'])if matched['admitted']else matched['baseline_pin']
  else:extra=torch.zeros_like(error)
  before_mask=syn.mask.detach().clone();prot=syn._protected_weight_mask().detach().clone();before_fast=syn.w_fast.detach().clone();before_slow=syn.w_slow.detach().clone()
  ptr=core.spiking_language_loop.w_projector;projector_pin=digest(ptr);theta_pin=digest(col.pyr.theta);theta_base_pin=digest(col.pyr.theta_base)
  gap=r['theta']-r['v'];row=dict(token=scope['token'],q_sha=scope['q_sha'],position=0,tick=tick,zone=zid,arm=arm,real_soma_spikes=int((post>0).sum()),local_silent=not bool(post.any()),near_cells=int((candidate>0).sum()),candidate_norm=float(candidate.norm()),sham_norm=float(sham.norm()),adjunct_norm=float(extra.norm()),adjunct_nonzero=int((extra!=0).sum()),counterfactual_uncalibrated_same_values=True,eligible_actual_contact=can_use,detached_marginal_dose_calibration=matched,modulation=mod,pre_afferent_sha=digest(pre),actual_g_ampa_sha=r['amp_sha'],transmission_gate=None if gate is None else [digest(g)for g in gate],post_spike_sha=digest(post),v_pre_sha=digest(r['v']),theta_eff_sha=digest(r['theta']),refr_sha=digest(r['refr']),mean_gap=float(gap.mean()),original_error_sha=digest(error),applied_error_sha=digest(error+extra)if bool(extra.any())else digest(error),mask_sha=digest(before_mask),protected_sha=digest(prot),projector_before_sha=projector_pin,theta_before_sha=theta_pin,adjunct_applied=bool(extra.any()))
  # Exactly one ordinary native writer, same true presynaptic/postspike, same
  # chemical/transmission/protection parameters, only local error adjunct.
  result=w0(syn,error+extra if row['adjunct_applied']else error,pre,post,*args,**kw)
  if expected is not None:assert state_pin(syn)==expected
  row['actual_native_writer_matches_detached_prediction']=True if expected is not None else None
  assert torch.equal(syn.mask,before_mask)and torch.equal(syn._protected_weight_mask(),prot)
  assert torch.equal(syn.w_fast[prot],before_fast[prot])and torch.equal(syn.w_slow[prot],before_slow[prot])
  assert core.spiking_language_loop.w_projector is ptr and digest(ptr)==projector_pin and digest(col.pyr.theta)==theta_pin and digest(col.pyr.theta_base)==theta_base_pin
  df=syn.w_fast-before_fast;ds=syn.w_slow-before_slow
  row.update(protected_weights_exact=True,mask_exact=True,projector_exact_during_writer=True,threshold_exact_during_writer=True,actual_native_delta_norm=float(torch.sqrt(df.square().sum()+ds.square().sum())),actual_native_delta_edges=int(((df!=0)|(ds!=0)).sum()),native_writer_calls=1)
  rows.append(row);return result
 @functools.wraps(c0)
 def components(self,q_vec,prefix,pos,*args,**kw):
  nonlocal scope,serial
  if self is not core or int(pos)!=0 or kw.get('cortical_learning')is not True:return c0(self,q_vec,prefix,pos,*args,**kw)
  assert scope is None
  serial+=1;scope=dict(token=serial,q_sha=digest(q_vec));capture.clear();seen.clear();start=len(rows)
  try:
   result=c0(self,q_vec,prefix,pos,*args,**kw)
   frames=tuple(result[1].zone_event_frames);lookup={(int(f.tick_id),int(z)):f for f in frames for z in f.active_zone_ids}
   total_event=any(bool((f.mesh_final_source>=0).any())for f in frames if isinstance(f.mesh_final_source,torch.Tensor))
   for row in rows[start:]:
    f=lookup.get((row['tick'],row['zone']));row['physical_frame_join']=f is not None
    if f is not None:
     z=row['zone'];assert digest(f.spikes_by_zone[z])==row['post_spike_sha']
     row['final_mesh_zone_winners']=int((f.mesh_final_source==z).sum())if isinstance(f.mesh_final_source,torch.Tensor)else None
     row['token_final_mesh_event']=total_event
   tokens.append(dict(token=serial,q_sha=scope['q_sha'],position=0,actual_frames=len(frames),actual_mesh_event=total_event,local_writers=len(rows)-start,adjunct_writers=sum(r['adjunct_applied']for r in rows[start:]),frame_join=sum(r['physical_frame_join']for r in rows[start:])))
   return result
  finally:scope=None;capture.clear();seen.clear()
 flat._language_token_components=components;neuron_cls.step=step;column_module._column_learn=writer
 try:yield dict(rows=rows,tokens=tokens)
 finally:flat._language_token_components=c0;neuron_cls.step=n0;column_module._column_learn=w0
