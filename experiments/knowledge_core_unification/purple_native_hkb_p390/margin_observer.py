"""Read-only native soma comparator and exact physical frame evidence.

No surrogate event, voltage edit, threshold edit, credit write or inference bias.
Observer is ephemeral and scoped to one core; restores all method bindings.
"""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import torch

def digest(x):return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@contextmanager
def observe(core):
 flat=type(core);columns={id(c.pyr):(i,c)for i,c in enumerate(core.moe_cortex.columns)}
 ncls=type(core.moe_cortex.columns[0].pyr);n0=ncls.step;c0=flat._language_token_components;g0=flat.pure_neural_generate_response
 active_source=None;active_position=None;capture=[];records=[]
 @wraps(g0)
 def generate(self,prompt,*args,**kw):
  nonlocal active_source
  if self is not core:return g0(self,prompt,*args,**kw)
  prior=active_source;active_source=sha256(prompt.encode()).hexdigest()
  try:return g0(self,prompt,*args,**kw)
  finally:active_source=prior
 @wraps(n0)
 def step(self,*args,**kw):
  if id(self)not in columns or active_source is None or active_position is None:return n0(self,*args,**kw)
  zid,col=columns[id(self)];tick=col._mod_ctx.get('clock_tick');assert type(tick)is int
  refractory=self.refr.detach().clone();out=n0(self,*args,**kw)
  v=out.v_s_pre_reset.detach();theta=out.theta_eff.detach();s=out.s.detach();err=out.error.detach()
  assert refractory.shape==v.shape==theta.shape==s.shape==err.shape and all(bool(torch.isfinite(x).all())for x in (v,theta,s,refractory,err))
  margin=v-theta;raw=margin>0.;blocked=raw&(refractory>0.);emitted=s>0.;free=refractory<=0.;near2=(margin<=0.)&(margin>-2.)&free;near5=(margin<=0.)&(margin>-5.)&free
  assert not bool((emitted&(~raw|~free)).any())
  amp=kw.get('g_ampa',args[0]if args else None)
  assert isinstance(amp,torch.Tensor)
  capture.append(dict(source=active_source,position=active_position,tick=tick,zone=zid,cells=s.numel(),raw_supra=int(raw.sum()),refractory_blocked=int(blocked.sum()),emitted=int(emitted.sum()),other_supra_suppressed=int((raw&free&~emitted).sum()),subthreshold_free=int(((margin<=0.)&free).sum()),near2=int(near2.sum()),near5=int(near5.sum()),max_margin=float(margin.max()),min_margin=float(margin.min()),mean_margin=float(margin.mean()),error_abs_mean=float(err.abs().mean()),error_abs_on_near5=float(err[near5].abs().mean())if bool(near5.any())else None,voltage_sha=digest(v),threshold_sha=digest(theta),refractory_sha=digest(refractory),spike_sha=digest(s),local_error_sha=digest(err),actual_g_ampa_sha=digest(amp),actual_g_ampa_norm=float(amp.norm())))
  return out
 @wraps(c0)
 def components(self,q_vec,prefix,pos,*args,**kw):
  nonlocal active_position
  if self is not core or active_source is None:return c0(self,q_vec,prefix,pos,*args,**kw)
  prior=active_position;active_position=int(pos);capture.clear()
  try:
   result=c0(self,q_vec,prefix,pos,*args,**kw)
   by={(int(f.tick_id),int(z)):f for f in result[1].zone_event_frames for z in f.active_zone_ids}
   seen=set()
   for row in capture:
    k=(row['tick'],row['zone']);assert k not in seen;seen.add(k);f=by.get(k)
    if f is None:row.update(frame_join=False,reason='physical_frame_not_returned')
    else:
     z=row['zone'];assert digest(f.spikes_by_zone[z])==row['spike_sha']
     raw_w=f.mesh_winner_zones;final_w=f.mesh_final_source
     row.update(frame_join=True,raw_mesh_winners=int((raw_w==z).sum())if isinstance(raw_w,torch.Tensor)else None,final_mesh_winners=int((final_w==z).sum())if isinstance(final_w,torch.Tensor)else None,final_mesh_zonal_count=int((final_w>=0).sum())if isinstance(final_w,torch.Tensor)else None)
     receipt=columns[id(core.moe_cortex.columns[z].pyr)][1]._apical_credit_slot(row['tick'])
     if receipt is not None:
      trace,stamp,current=receipt;assert stamp==row['tick']
      row['exact_pre_afferent_sha']=digest(trace[0]);row['exact_pre_afferent_norm']=float(trace[0].norm());row['exact_trace_post_sha']=digest(trace[3]);assert row['exact_trace_post_sha']==row['spike_sha']
      row['exact_transmission_gate_sha']=tuple(digest(x)for x in trace[4])if trace[4]is not None else None
     else:row['exact_pre_afferent_sha']=None
    records.append(row)
   for tick,z in sorted(by.keys()-seen):
    records.append(dict(source=active_source,position=active_position,tick=tick,zone=z,frame_join=False,reason='frame_without_comparator_capture'))
   return result
  finally:active_position=prior;capture.clear()
 ncls.step=step;flat._language_token_components=components;flat.pure_neural_generate_response=generate
 try:yield records
 finally:ncls.step=n0;flat._language_token_components=c0;flat.pure_neural_generate_response=g0
