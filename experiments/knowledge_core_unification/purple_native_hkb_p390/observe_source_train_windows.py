"""Read-only physical training position/frame observer for default or full window."""
import contextlib,functools
import torch
from .margin_observer import digest
@contextlib.contextmanager
def observe(core,full):
 flat=type(core);orig=flat._language_token_components;records=[]
 @functools.wraps(orig)
 def components(self,q_vec,prefix,pos,*args,**kw):
  if self is not core or kw.get('cortical_learning')is not True:return orig(self,q_vec,prefix,pos,*args,**kw)
  assert not kw.get('mesh_recovery_extra_windows',0)
  begin=int(core.chemistry.tick);result=orig(self,q_vec,prefix,pos,*args,**kw);elapsed=int(core.chemistry.tick)-begin
  out=result[1];frames=tuple(out.zone_event_frames)
  if full:assert len(frames)==int(core._require_life().cfg.ticks_per_token)
  rows=[]
  for f in frames:
   final=f.mesh_final_source;assert isinstance(final,torch.Tensor)
   rows.append(dict(tick=int(f.tick_id),actual_zonal_winners=int((final>=0).sum()),actual_final_source_sha=digest(final),actual_zonal_spikes_sha=digest(f.spikes_by_zone),actual_mesh_activity_sha=digest(f.mesh_activity)))
  presented=getattr(out,'presented_input',None)
  records.append(dict(token=len(records)+1,position=int(pos),phase='onset'if pos==0 else 'continuation_eos'if pos==1 else 'other',q_sha=digest(q_vec),actual_input_sha=digest(presented)if isinstance(presented,torch.Tensor)else None,physical_frames=len(frames),actual_component_ticks=elapsed,actual_mesh_event=any(r['actual_zonal_winners']>0 for r in rows),frames=rows))
  return result
 flat._language_token_components=components
 try:yield records
 finally:flat._language_token_components=orig
