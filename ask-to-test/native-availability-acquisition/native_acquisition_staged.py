"""Issue #22 8137649071: genuinely native A first, fixed full physical B, availability-only quiet selection."""
from __future__ import annotations
import argparse,collections,copy,dataclasses,functools,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import panel,free,check_vocab,digest,rank_metrics
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--phase',choices=('A','B','B_eval'),required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--quiet-eval',type=int,choices=(0,2));a=p.parse_args();a.data.mkdir(parents=True,exist_ok=True)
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
def native_A_phase():
 emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'issue':8137649071,'seed':a.seed,'initial':state(),'all_cases':[dataclasses.asdict(r)for r in cases],
 'preregister':{'A_max_waves':3,'each_wave_train_repetitions':3,'A_stop_train_exact_min':3,'A_gate_new_heldout_min':1,'A_gate_train_exact_min':2,'B_waves':1,'training_full_windows':True,'training_ticks_per_token':c.life.cfg.ticks_per_token,'free_adaptive':True,'release_default':True,'free_recovery_cap':1,'quiet_doses':[0,2],'select_by':'train-only first available, ties quiet0'}})
 baseline_A=eval_cases('initial-A',cases_by['A']['train']+cases_by['A']['heldout'])
 initial_A=keys(baseline_A);initial_Aheld=keys(baseline_A,'heldout')
 chosen=0
 for wave in range(1,4):
  train('native-A', 'A',wave)
  if not c.chemistry.is_awake:
   emit({'stage':'summary','status':'A_native_physiology_not_awake','seed':a.seed,'wave':wave});raise SystemExit(0)
  chosen,s0,s2=availability_pair(f'A-wave{wave}',cases_by['A']['train'])
  # Actual chosen quiet exposure is now the next training/pre-B endpoint, not a heldout-tuned option.
  if chosen:quiet(chosen,f'A-wave{wave}-selected')
  if len(keys(s2 if chosen else s0))>=3:break
 A=eval_cases('native-A-final',cases_by['A']['train']+cases_by['A']['heldout'])
 a_keys=keys(A);new_Aheld=keys(A,'heldout')-initial_Aheld;Atrain=keys(A,'train')
 emit({'stage':'A_gate','initial_A':sorted(initial_A),'native_A_exact':sorted(a_keys),'new_native_heldout_A':sorted(new_Aheld),'actual_train_exact':len(Atrain),'accepted':len(new_Aheld)>=1 and len(Atrain)>=2})
 if not new_Aheld or len(Atrain)<2:
  emit({'stage':'summary','status':'A_gate_abstain_before_B','seed':a.seed,'native_A_exact':len(a_keys),'new_heldout_A':len(new_Aheld),'trained_waves':wave});raise SystemExit(0)

 snap=c.export_runtime_state();meta={'seed':a.seed,'wave':wave,'A_keys':sorted(a_keys),'new_Aheld':sorted(new_Aheld),'owner':state()}
 torch.save(snap,a.data/'A.pt');(a.data/'A.json').write_text(json.dumps(meta))
 emit({'stage':'summary','status':'A_gate_accepted_saved_disposable_owner','seed':a.seed,'native_A_exact':len(a_keys),'new_heldout_A':len(new_Aheld),'trained_waves':wave,'owner':meta['owner']})

def native_B_phase():
 meta=json.loads((a.data/'A.json').read_text());assert meta['seed']==a.seed
 snap=torch.load(a.data/'A.pt',map_location='cpu',weights_only=True);restore(snap,meta['owner']);del snap
 emit({'stage':'restored_A','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','seed':a.seed,'owner':state(),'A_keys':meta['A_keys'],'new_Aheld':meta['new_Aheld']})
 wave=meta['wave'];a_keys=set(meta['A_keys']);new_Aheld=set(meta['new_Aheld'])
 preB=eval_cases('pre-B-baseline',cases_by['B']['train']+cases_by['B']['heldout']);preBkeys=keys(preB)
 train('native-B','B',wave+1)
 if not c.chemistry.is_awake:emit({'stage':'summary','status':'B_not_awake','seed':a.seed});return
 postB=state();snap=c.export_runtime_state();torch.save(snap,a.data/'B.pt');del snap
 chosen,s0,s2=availability_pair('B',cases_by['B']['train'])
 meta.update(postB=postB,chosen=chosen,preBkeys=sorted(preBkeys))
 (a.data/'B.json').write_text(json.dumps(meta));assert state()==postB
 emit({'stage':'summary','status':'B_native_saved_availability_selected','seed':a.seed,'chosen_postB_quiet':chosen,'postB':postB})
def eval_B_phase():
 assert a.quiet_eval is not None
 meta=json.loads((a.data/'B.json').read_text());assert meta['seed']==a.seed
 snap=torch.load(a.data/'B.pt',map_location='cpu',weights_only=True);restore(snap,meta['postB']);del snap
 emit({'stage':'restored_B','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','seed':a.seed,'owner':state(),'quiet':a.quiet_eval,'eligible_quiet':meta['chosen']})
 q=a.quiet_eval
 if q:quiet(q,f'B-quiet{q}-all')
 endpoint=state();all_cases=cases_by['A']['train']+cases_by['A']['heldout']+cases_by['B']['train']+cases_by['B']['heldout']
 rr=eval_cases(f'B-quiet{q}-all',all_cases)
 old=keys([r for r in rr if r['family']=='A']);new=keys([r for r in rr if r['family']=='B']);a_keys=set(meta['A_keys']);new_Aheld=set(meta['new_Aheld']);preBkeys=set(meta['preBkeys'])
 result={'A_retained':sorted(a_keys&old),'new_A_heldout_retained':sorted(new_Aheld&old),'B_acquired':sorted(new-preBkeys),'B_heldout_acquired':sorted(keys([r for r in rr if r['family']=='B'],'heldout')-preBkeys)}
 if q==meta['chosen']:
  r0=eval_cases('B-selected-release-off',all_cases,release=False)
  r1=eval_cases('B-selected-release-on',all_cases,release=True)
  assert state()==endpoint
 emit({'stage':'summary','status':'completed_quiet_endpoint','seed':a.seed,'quiet':q,'quiet_result':result,'selected_by_train_only':q==meta['chosen'],'exact_rollback':state()==endpoint})
try:
 if a.phase=='A':native_A_phase()
 elif a.phase=='B':native_B_phase()
 else:eval_B_phase()
finally:c.close()
