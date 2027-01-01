"""Exact named non-projector SLL reciprocal encoder swap, FIT only."""
from pathlib import Path
import torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y466.capture import route,observe
from ziwago.organism.trainer_handoff import data_sha256
NAMES=('mesh_vector_encoder','temporal_encoder')
SUBSETS=((NAMES[0],),(NAMES[1],),NAMES)

def capture(core,path):
 loop=core.spiking_language_loop;enc={k:getattr(loop,k).detach().cpu().clone() for k in NAMES};axis=getattr(loop,'decoder_axis',None);meta=dict(owner_sha=state_hash(core),rng_sha=rng_pin(),clock=clocks(core),learned_sha=learned(core),projector_sha=data_sha256(loop.w_projector),architecture=loop.architecture_id,registry_sha=data_sha256(loop.token_ids),axis_present=axis is not None,axis_sha=None if axis is None else data_sha256(axis),encoder_sha={k:data_sha256(v) for k,v in enc.items()},encoder_shape={k:list(v.shape) for k,v in enc.items()})
 torch.save(core.export_runtime_state(),path);return enc,meta

def same_read(a,b,ids=None):
 ra=[r for r in a['rows'] if ids is None or r['id'] in ids];rb=[r for r in b['rows'] if ids is None or r['id'] in ids]
 return [(r['id'],r['position'],r['x']['sha'],r['scores_sha'],r['selected']) for r in ra]==[(r['id'],r['position'],r['x']['sha'],r['scores_sha'],r['selected']) for r in rb]

def read(core,lex,session,cases):
 lg=[]
 with route(core,lex,session,lg):o=observe(core,cases,True)
 return dict(read=o,transport=lg)

def swap_read(core,lex,session,cases,source,names):
 loop=core.spiking_language_loop;before=state_hash(core);rp=rng_pin();t=clocks(core);learn=learned(core);paths=[('spiking_language_loop',k) for k in names];snap=core.export_runtime_state(reuse_tensors=True,versions={});old={k:getattr(loop,k).detach().clone() for k in names};cp=data_sha256(_masked(snap,paths));assert all(data_sha256(snap['spiking_language_loop'][k])==data_sha256(v) for k,v in old.items());rec=dict(names=names,before_sha=before,complement_sha=cp,rng_sha=rp,clock=t,learned_sha=learn,original_sha={k:data_sha256(v) for k,v in old.items()},selected_source_sha={k:data_sha256(source[k]) for k in names})
 try:
  with torch.no_grad():
   for k in names:
    v=getattr(loop,k);s=source[k];assert v.shape==s.shape and v.dtype==s.dtype and torch.isfinite(s).all();v.copy_(s.to(v.device));assert torch.equal(v.cpu(),s)
  assert data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),paths))==cp and rng_pin()==rp and clocks(core)==t and learned(core)==learn;rec['applied_sha']=state_hash(core);rec['exact_nonselected']=True;rec['native']=read(core,lex,session,cases);assert state_hash(core)==rec['applied_sha'] and rng_pin()==rp and clocks(core)==t and learned(core)==learn
 finally:
  with torch.no_grad():
   for k,v in old.items():getattr(loop,k).copy_(v)
  assert state_hash(core)==before and rng_pin()==rp and clocks(core)==t and learned(core)==learn
 rec['restored_exact']=True;return rec

def study(core,lex,session,A,B,fits,result,save,Aenc,Ameta,Apath,Bpath,prior):
 old=fits[:2];Benc,Bmeta=capture(core,Bpath);result['B_checkpoint']=Bmeta;result['encoder_comparison']={k:dict(A_sha=Ameta['encoder_sha'][k],B_sha=Bmeta['encoder_sha'][k],delta=float((Aenc[k].double()-Benc[k].double()).norm()),shape=list(Aenc[k].shape),changed=not torch.equal(Aenc[k],Benc[k])) for k in NAMES};assert Ameta['architecture']==Bmeta['architecture'] and Ameta['registry_sha']==Bmeta['registry_sha'];bpin=state_hash(core);rp=rng_pin();bc=clocks(core);result['B_rest_stock']=read(core,lex,session,fits);stock_match=same_read(result['B_rest_stock']['read'],prior['fit']['B_stock']);result['B_stock_parity']=stock_match
 if not stock_match:result['refused']='B_stock_actual_parity_failed';result['B_restored_exact']=state_hash(core)==bpin;save();return False
 set_projector(core,A);result['B_rest_Astar']=read(core,lex,session,fits);prior_match=same_read(result['B_rest_Astar']['read'],prior['fit']['B_prior']);result['B_prior_parity']=prior_match
 if not prior_match:set_projector(core,B);assert state_hash(core)==bpin;result['refused']='B_prior_actual_parity_failed';result['B_restored_exact']=True;save();return False
 result['B_swaps']=[];save()
 for names in SUBSETS:
  arm=swap_read(core,lex,session,fits,Aenc,names);result['B_swaps'].append(arm);save();print('B_swap',names,arm['native']['read']['report']['completed_correct'],flush=True)
 set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==bc
 # Reciprocal only under actual exact same-run checkpoint and current requalified A source.
 try:
  sa=torch.load(Apath,weights_only=False,map_location='cpu');core.load_runtime_state(sa,remove_missing_attributes=True);del sa;exact=(state_hash(core)==Ameta['owner_sha'] and rng_pin()==Ameta['rng_sha'] and clocks(core)==tuple(Ameta['clock']) and learned(core)==Ameta['learned_sha'] and data_sha256(core.spiking_language_loop.w_projector)==Ameta['projector_sha'] and session['memory'].current());result['reciprocal_A_checkpoint_exact']=exact
  if not exact:result['reciprocal_refused']='A_checkpoint_or_current_memory_mismatch';return True
  result['A_requalified_baseline']=read(core,lex,session,old);match=same_read(result['A_requalified_baseline']['read'],result['A_original_baseline']);result['reciprocal_A_baseline_parity']=match;result['A_swaps']=[];save()
  if match:
   for names in SUBSETS:
    arm=swap_read(core,lex,session,old,Benc,names);result['A_swaps'].append(arm);save();print('A_swap',names,arm['native']['read']['report']['completed_correct'],flush=True)
  else:result['reciprocal_refused']='current_requalified_A_native_baseline_parity_failed'
 finally:
  sb=torch.load(Bpath,weights_only=False,map_location='cpu');core.load_runtime_state(sb,remove_missing_attributes=True);del sb;assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==bc and learned(core)==Bmeta['learned_sha'];result['B_restored_exact']=True;save()
 return True
