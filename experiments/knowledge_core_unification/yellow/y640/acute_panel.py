"""Exact reciprocal acute payload, no learned map/clock/phase/eligibility swap."""
from pathlib import Path
import math
import torch
from experiments.knowledge_core_unification.yellow.y443.state import paths as phys_paths,_get,_set,_serial_path,_masked
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y639.encoder_panel import read,same_read
from ziwago.organism.trainer_handoff import data_sha256
MESH=('moe_cortex','synaptic_mesh','population_state')
GROUPS=('mesh_only','acute_only','joint')

def selected(core,group):
 if group=='mesh_only':return (MESH,)
 if group=='acute_only':return phys_paths(core)
 if group=='joint':return (MESH,)+phys_paths(core)
 raise ValueError('preregistered state group')

def chemistry_ok(core):
 core.chemistry._validate_owned_state();v=core.chemistry.zone_load
 if not isinstance(v,torch.Tensor) or v.shape!=(core.chemistry.n_zones,) or not bool(torch.isfinite(v).all()) or bool((v<0).any()):raise ValueError('invalid native zone load')

def capture(core,path):
 chemistry_ok(core);paths=selected(core,'joint');vals=[]
 for k in paths:
  v=_get(core,k)
  if isinstance(v,torch.Tensor):
   if not bool(torch.isfinite(v).all()):raise ValueError('nonfinite actual acute payload')
   vals.append(v.detach().cpu().clone())
  elif type(v) is float and math.isfinite(v):vals.append(v)
  else:raise ValueError('unsupported actual acute payload')
 phase=str(core.chemistry.phase);payload=dict(paths=paths,values=tuple(vals),phase=phase,sha=data_sha256((paths,tuple(vals),phase)));meta=dict(owner_sha=state_hash(core),rng_sha=rng_pin(),clock=clocks(core),learned_sha=learned(core),projector_sha=data_sha256(core.spiking_language_loop.w_projector),phase=phase,mesh_tick=core.moe_cortex.synaptic_mesh.last_tick_id,payload_sha=payload['sha'],payload_count=len(paths),mesh_sha=data_sha256(vals[0]),phys_sha=data_sha256((paths[1:],tuple(vals[1:]))));torch.save(core.export_runtime_state(),path);return payload,meta

def swap_read(core,lex,session,cases,source,group):
 names=selected(core,group);before=state_hash(core);rp=rng_pin();t=clocks(core);learn=learned(core);phase=str(core.chemistry.phase);mesh_tick=core.moe_cortex.synaptic_mesh.last_tick_id;chemistry_ok(core);assert tuple(source['paths'])==selected(core,'joint') and data_sha256((source['paths'],source['values'],source['phase']))==source['sha'];src=dict(zip(source['paths'],source['values'],strict=True));snap=core.export_runtime_state(reuse_tensors=True,versions={});old={};paths=[];rec=dict(group=group,selected_count=len(names),before_sha=before,rng_sha=rp,clock=t,learned_sha=learn,phase=phase,mesh_tick=mesh_tick,source_payload_sha=source['sha'],status='pending')
 try:
  if source['phase']!=phase:raise ValueError('source and receiver phase differ')
  for k in names:
   v=_get(core,k);a=src[k];sp,sv=_serial_path(snap,k);assert data_sha256(sv)==data_sha256(v);paths.append(sp)
   if isinstance(v,torch.Tensor):
    if not isinstance(a,torch.Tensor) or v.dtype!=a.dtype or v.shape!=a.shape or not bool(torch.isfinite(a).all()):raise ValueError('actual payload geometry/type mismatch')
    old[k]=v.detach().cpu().clone()
   elif type(v) is float and type(a) is float and math.isfinite(a):old[k]=v
   else:raise ValueError('actual scalar mismatch')
  assert len(set(paths))==len(paths);cp=data_sha256(_masked(snap,paths));rec.update(complement_sha=cp,selected_paths=paths,original_selected_sha=data_sha256(tuple((k,old[k]) for k in names)),source_selected_sha=data_sha256(tuple((k,src[k]) for k in names)))
  for k in names:_set(core,k,src[k])
  # Native owned-state guard before any actual evaluation. No clamp/override.
  chemistry_ok(core);assert str(core.chemistry.phase)==phase and core.moe_cortex.synaptic_mesh.last_tick_id==mesh_tick and clocks(core)==t and rng_pin()==rp and learned(core)==learn;assert data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),paths))==cp and all(data_sha256(_get(core,k))==data_sha256(src[k]) for k in names);rec['exact_nonselected']=True;rec['applied_sha']=state_hash(core);rec['native']=read(core,lex,session,cases);assert state_hash(core)==rec['applied_sha'] and clocks(core)==t and rng_pin()==rp and learned(core)==learn;rec['status']='complete'
 except ValueError as ex:rec.update(status='refused',reason=str(ex))
 finally:
  for k,v in old.items():_set(core,k,v)
  chemistry_ok(core);assert state_hash(core)==before and rng_pin()==rp and clocks(core)==t and learned(core)==learn and core.moe_cortex.synaptic_mesh.last_tick_id==mesh_tick
 rec['restored_exact']=True;return rec

def study(core,lex,session,A,B,fits,result,save,Apay,Ameta,Apath,Bpath,prior):
 old=fits[:2];Bpay,Bmeta=capture(core,Bpath);result['B_checkpoint']=Bmeta;result['state_payloads']=dict(A_sha=Apay['sha'],B_sha=Bpay['sha'],mesh_delta=float((Apay['values'][0].double()-Bpay['values'][0].double()).norm()),same_phase=Apay['phase']==Bpay['phase'],phys_count=len(Apay['paths'])-1);bpin=state_hash(core);rp=rng_pin();bc=clocks(core);result['B_rest_stock']=read(core,lex,session,fits);ok=same_read(result['B_rest_stock']['read'],prior['B_rest_stock']['read']);result['B_stock_parity']=ok
 if not ok:result['refused']='B_stock_parity';result['B_restored_exact']=state_hash(core)==bpin;save();return False
 set_projector(core,A);result['B_rest_Astar']=read(core,lex,session,fits);ok=same_read(result['B_rest_Astar']['read'],prior['B_rest_Astar']['read']);result['B_prior_parity']=ok
 if not ok:set_projector(core,B);assert state_hash(core)==bpin;result['B_restored_exact']=True;result['refused']='B_prior_parity';save();return False
 result['B_swaps']=[];save()
 for group in GROUPS:
  r=swap_read(core,lex,session,fits,Apay,group);result['B_swaps'].append(r);save();print('B_acute',group,r['status'],r.get('native',{}).get('read',{}).get('report',{}).get('completed_correct'),flush=True)
 set_projector(core,B);assert state_hash(core)==bpin and clocks(core)==bc and rng_pin()==rp
 try:
  sa=torch.load(Apath,weights_only=False,map_location='cpu');core.load_runtime_state(sa,remove_missing_attributes=True);del sa;exact=state_hash(core)==Ameta['owner_sha'] and rng_pin()==Ameta['rng_sha'] and clocks(core)==tuple(Ameta['clock']) and learned(core)==Ameta['learned_sha'] and session['memory'].current();result['reciprocal_A_checkpoint_exact']=exact
  if not exact:result['reciprocal_refused']='A_checkpoint_or_current_memory_mismatch';return True
  result['A_requalified_baseline']=read(core,lex,session,old);match=same_read(result['A_requalified_baseline']['read'],result['A_original_baseline']);result['reciprocal_A_baseline_parity']=match;result['A_swaps']=[];save()
  if match:
   for group in GROUPS:
    r=swap_read(core,lex,session,old,Bpay,group);result['A_swaps'].append(r);save();print('A_acute',group,r['status'],r.get('native',{}).get('read',{}).get('report',{}).get('completed_correct'),flush=True)
  else:result['reciprocal_refused']='current_requalified_A_native_baseline_parity_failed'
 finally:
  sb=torch.load(Bpath,weights_only=False,map_location='cpu');core.load_runtime_state(sb,remove_missing_attributes=True);del sb;assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==bc and learned(core)==Bmeta['learned_sha'];result['B_restored_exact']=True;save()
 return True
