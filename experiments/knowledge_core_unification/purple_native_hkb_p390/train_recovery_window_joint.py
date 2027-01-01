"""Experimental native fixed-full temporal training recovery observer.

Use only supported native mesh_recovery_extra_windows API with full temporal
frames. Joint cap1 for actual missing onset and teacher EOS continuation, no inference recovery.
Sham changes only the extra real physical input's orientation, same norm.
No direct spike, token, logit, threshold, synapse or mask edit.
"""
import contextlib,functools
import torch
from .margin_observer import digest

@contextlib.contextmanager
def observe_training_recovery(core,arm):
 if arm not in ('full-stock','recovery','sham'):raise ValueError('unknown full-window source arm')
 life=core._require_life();assert life.cfg.language_full_window is True
 flat=type(core);ltype=type(life);c0=flat._language_token_components;p0=ltype.present
 scope=None;records=[];serial=0
 @functools.wraps(p0)
 def present(self,owner,x,*args,**kw):
  if self is not life or owner is not core or scope is None:return p0(self,owner,x,*args,**kw)
  assert kw.get('plastic_override')is True
  index=len(scope['windows']);extra=kw.get('token_event_at_start',True)is False and kw.get('dwell_refractory_continuation')is False
  assert index in (0,1)
  if extra:
   assert index==1 and scope['position']in (0,1) and arm in ('recovery','sham')and not scope['windows'][0]['final_zonal_event']
   assert digest(x)==scope['windows'][0]['base_input_sha']
  else:assert index==0
  y=torch.roll(x,17,dims=-1)if extra and arm=='sham'else x
  assert torch.allclose(x.norm(),y.norm(),rtol=1e-6,atol=1e-7)
  before=int(core.chemistry.tick);result=p0(self,owner,y,*args,**kw);ticks=int(core.chemistry.tick)-before
  frames=tuple(result.zone_event_frames);assert ticks==len(frames)and len(frames)==int(life.cfg.ticks_per_token)
  feature=[]
  for f in frames:
   final=f.mesh_final_source;assert isinstance(final,torch.Tensor)
   feature.append(dict(tick=int(f.tick_id),actual_zonal_winners=int((final>=0).sum()),actual_final_source_sha=digest(final),actual_mesh_activity_sha=digest(f.mesh_activity),actual_zonal_spikes_sha=digest(f.spikes_by_zone)))
  scope['windows'].append(dict(index=index,extra=extra,token_onset_event=not extra,base_input_sha=digest(x),presented_input_sha=digest(y),input_norm=float(x.norm()),presented_norm=float(y.norm()),physical_ticks=ticks,final_zonal_event=any(z['actual_zonal_winners']>0 for z in feature),frames=feature))
  return result
 @functools.wraps(c0)
 def components(self,q_vec,prefix,pos,*args,**kw):
  nonlocal scope,serial
  if self is not core or kw.get('cortical_learning')is not True:return c0(self,q_vec,prefix,pos,*args,**kw)
  assert scope is None;serial+=1;pos=int(pos)
  requested=(1 if arm in ('recovery','sham')and pos in (0,1) else 0)
  kw['mesh_recovery_extra_windows']=requested
  scope=dict(token=serial,position=pos,phase='onset'if pos==0 else 'continuation_eos'if pos==1 else 'other',q_sha=digest(q_vec),requested_extra_cap=requested,windows=[])
  try:
   result=c0(self,q_vec,prefix,pos,*args,**kw)
   windows=scope['windows'];assert 1<=len(windows)<=requested+1 and (pos in (0,1)or len(windows)==1)
   expected=[f for w in windows for f in w['frames']];frames=tuple(result[1].zone_event_frames)
   assert [f['tick']for f in expected]==[int(f.tick_id)for f in frames]
   for f,z in zip(frames,expected,strict=True):
    assert digest(f.mesh_final_source)==z['actual_final_source_sha']and digest(f.mesh_activity)==z['actual_mesh_activity_sha']and digest(f.spikes_by_zone)==z['actual_zonal_spikes_sha']
   report=getattr(result[1],'dwell_telemetry',{})or {}
   if requested:
    assert report.get('recovery_extra_windows_used')==len(windows)-1
    assert report.get('recovery_total_ticks')==len(frames)
   scope.update(exact_full_frames=True,actual_extra_windows=len(windows)-1,actual_physical_ticks=len(frames),actual_mesh_event=any(w['final_zonal_event']for w in windows))
   records.append(scope);return result
  finally:scope=None
 flat._language_token_components=components;ltype.present=present
 try:yield records
 finally:flat._language_token_components=c0;ltype.present=p0
