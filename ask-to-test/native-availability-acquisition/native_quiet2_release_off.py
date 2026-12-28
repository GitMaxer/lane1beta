"""Supplement #22: untested quiet2/release-off cell of actual post-B endpoint factorial."""
from __future__ import annotations
import argparse,collections,copy,dataclasses,functools,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import panel,free,check_vocab,digest,rank_metrics
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--q2-on',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(r):print(json.dumps(r,allow_nan=False),flush=True)
def jsafe(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()if x.numel()<=256 else {'shape':list(x.shape),'sha':data_sha256(x)}
 if isinstance(x,dict):return {str(k):jsafe(v)for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [jsafe(v)for v in x]
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,float)and not np.isfinite(x):return None
 return x if x is None or isinstance(x,(bool,int,float,str))else repr(type(x))
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));loop=c.spiking_language_loop;loop.ensure_tokens(ids);check_vocab(c,ids)
mesh=c.moe_cortex.synaptic_mesh
all_cases,_=panel(c,size='historical');cases=[r for r in all_cases if r.family in ('A','B')and (r.split=='heldout'or '-train-2-'not in r.key)]
cases_by={f:{sp:[r for r in cases if r.family==f and r.split==sp]for sp in ('train','heldout')}for f in ('A','B')}
assert all(len(cases_by[f][sp])==4 for f in ('A','B')for sp in ('train','heldout'))
assert c.learning_enabled and c.life.learning_enabled and loop.learning_enabled and not c.life.cfg.language_full_window
# Source native updates only; no external W fit/checkpoint. Full physical training toggles source flag
# solely for each fixed training wave, then restores adaptive generation before every evaluation.
def weights():
 return {'W':data_sha256(loop.w_projector),'E':data_sha256(loop.mesh_vector_encoder),'T':data_sha256(loop.temporal_encoder),
 'mesh':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),'router':data_sha256(c.moe_cortex.w_router),
 'core':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask)for k in ('w_ff','w_rec','w_fb')]for col in c.moe_cortex.columns])}
def state():
 return {'full':digest(c),'durable':weights(),'clock':int(c.chemistry.tick),'phase':c.chemistry.phase,
 'zone_ado':c.chemistry.zone_ado.tolist(),'global_ado':float(c.chemistry.s.ado),'ATP':c.chemistry.zone_atp.tolist(),
 'ACh':float(c.chemistry.s.ach),'vocab':len(loop.token_ids),'full_window':c.life.cfg.language_full_window}
def obs_frame(f):
 mask=loop._final_zonal_source_mask(f)if getattr(f,'mesh_activity',None)is not None else None
 return {'tick':int(f.tick_id),'cortical_spikes':int(f.spikes_by_zone.count_nonzero()),'zonal_events':int(mask.count_nonzero())if isinstance(mask,torch.Tensor)else None,
 'mesh_events':int(f.mesh_final_source.count_nonzero())if isinstance(getattr(f,'mesh_final_source',None),torch.Tensor)else None}
def eval_cases(label,items,release=True):
 before=state();rr=[]
 assert c.chemistry.is_awake and not c.life.cfg.language_full_window
 with ExternalEvaluationBackupCache()as cache:
  for case in items:
   windows=[];orig=c.life.present;prior=vars(c.life).get('present');had='present'in vars(c.life)
   @functools.wraps(orig)
   def present(*args,**kwargs):
    out=orig(*args,**kwargs);frames=list(out.zone_event_frames)
    windows.append({'frames':[obs_frame(f)for f in frames],'combined_spikes':int(out.combined_spikes.count_nonzero())})
    return out
   c.life.present=present
   try:r=free(c,case,ids,cache,recovery=1,release=release,max_tokens=3)
   finally:
    if had:c.life.present=prior
    else:del c.life.present
   rr.append(r|{'actual_physical_windows':windows})
 assert state()==before
 emit({'stage':'free','label':label,'release':release,'exact_restore':True,'owner':before,'rows':rr})
 return rr
def restore(s,expected):
 c.load_runtime_state(s,remove_missing_attributes=True);assert state()==expected
def quiet(n,label):
 before=state();assert c.chemistry.is_awake
 for _ in range(n):c.life.tick(c,torch.zeros(c.moe_cortex.n_in))
 after=state();assert after['clock']-before['clock']==n
 emit({'stage':'quiet','label':label,'actual_ticks':n,'before':before,'after':after,'durable_exact':before['durable']==after['durable']})
 return after
def first_available(rows):
 return sum(bool(r['full_rank']and r['full_rank'][0]['eventful'])for r in rows)
def train(label,family,wave):
 before=state();rows=[];learnrows=[]
 pairs=[TokenizedDialogPair('ask_to_test_actual_native_availability',c.encode_text(x.prompt),[x.target],1.,split='train')for _ in range(3)for x in cases_by[family]['train']]
 original=c._language_token_distribution;oldlearn=loop.learn;had='learn'in vars(loop);prior=vars(loop).get('learn')
 @functools.wraps(original)
 def observer(*args,**kwargs):
  out=original(*args,**kwargs);tokens,scores,f,_=out;assert tokens==ids and scores.shape==(len(ids),)
  prefix=list(args[1]if len(args)>1 else kwargs['prefix']);pos=int(args[2]if len(args)>2 else kwargs['pos'])
  frames=[obs_frame(t)for t in f.zone_event_frames];event=bool(loop.last_spike_nonzero)
  rows.append({'position':pos,'prefix':prefix,'eventful':event,'score_sha':data_sha256(scores),'raw_argmax':int(ids[int(scores.argmax())])if event else None,'frames':frames})
  return out
 @functools.wraps(oldlearn)
 def observe_learn(out,target_token,*args,**kwargs):
  res=oldlearn(out,target_token,*args,**kwargs)
  learnrows.append({'target':int(target_token),'frames':[int(f.tick_id)for f in out.zone_event_frames],'actual_updated':bool(res.get('updated')),'metrics':jsafe(res)})
  return res
 c._language_token_distribution=observer;loop.learn=observe_learn;c.life.cfg.language_full_window=True
 try:
  result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),mesh_recovery_extra_windows=0)
 finally:
  c.life.cfg.language_full_window=False;del c._language_token_distribution
  if had:loop.learn=prior
  else:del loop.learn
 after=state();check_vocab(c,ids)
 keys=('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','pair_training_status_counts','pair_training_statuses')
 emit({'stage':'train','label':label,'family':family,'wave':wave,'before':before,'after':after,'native_training_receipt':{k:jsafe(result.get(k))for k in keys},
      'physical_ticks':after['clock']-before['clock'],'declared_target_positions':len(pairs)*2,'actual_distributions':rows,'actual_learning':learnrows})
 return after
def availability_pair(label,items):
 anchor=state();s=c.export_runtime_state();s0=eval_cases(label+'-quiet0-trainonly',items);q2=quiet(2,label+'-quiet2');s2=eval_cases(label+'-quiet2-trainonly',items)
 chosen=2 if first_available(s2)>first_available(s0)else 0
 emit({'stage':'availability_selection','label':label,'quiet0_first_available':first_available(s0),'quiet2_first_available':first_available(s2),'chosen_quiet':chosen,'rule':'strictly greater train-only first-zonal decision availability, ties zero','quiet2_durable_exact':q2['durable']==anchor['durable']})
 restore(s,anchor);del s
 return chosen,s0,s2
def keys(rows,split=None):
 return {r['case_id']for r in rows if r['exact_eos']and (split is None or r['split']==split)}

try:
 meta=json.loads((a.data/'B.json').read_text());assert meta['seed']==a.seed and meta['chosen']==0
 snap=torch.load(a.data/'B.pt',map_location='cpu',weights_only=True);restore(snap,meta['postB']);del snap
 prior=[json.loads(l)for l in a.q2_on.open()]
 baseline=next(r for r in prior if r['stage']=='free'and r['label']=='B-quiet2-all')
 assert baseline['release'] and baseline['exact_restore']
 emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','seed':a.seed,'actual_postB':state(),'reference_q2_endpoint':baseline['owner'],'scope':'Supplementary q2 release-off, predeclared dose2 same as first protocol; no changes to source, target or initial owner, no forced spike'})
 q=quiet(2,'supplementary-quiet2')
 assert q==baseline['owner']
 all_eval=cases_by['A']['train']+cases_by['A']['heldout']+cases_by['B']['train']+cases_by['B']['heldout']
 rows=eval_cases('B-quiet2-release-off',all_eval,release=False)
 assert state()==q
 emit({'stage':'summary','status':'complete','seed':a.seed,'same_actual_q2_endpoint':True,'exact_rollback':True,
 'A_exact':sorted(keys([r for r in rows if r['family']=='A'])),'B_exact':sorted(keys([r for r in rows if r['family']=='B'])),'first_available':first_available(rows)})
finally:c.close()
