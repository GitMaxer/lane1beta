"""Frozen EXACT prior native W/owner, targeted prior late-no-Mesh failures
and success controls. Same prompt and readout, bounded native recovery cap
0/1/2/4, actual physical window receipts. No forced EOS or training."""
import argparse,collections,gzip,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--reference',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--novelty',type=Path,required=True)
p.add_argument('--source-sha',default='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
with gzip.open(a.reference,'rt') as f:ref={x['stage']:x for x in map(json.loads,f)}
assert ref['start']['mode']=='consistent' and ref['start']['seed']==a.seed and ref['start']['source_sha']==a.source_sha
assert ref['free']['exact_restore'] and ref['free']['nonW_exact']
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(16,1024),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words={'A':('red','tan'),'B':('cat','dog')}
ids={w:c.encode_text(w) for vs in words.values() for w in vs}
assert all(len(x)==1 for x in ids.values())
ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
# Reproduce exact prior initial tokenizer observations and owner.
for r in ref['start']['rows']:assert c.encode_text(r['prompt'])==r['ids']
anchor=digest(c);nonW=digest(c,True);initialW=data_sha256(loop.w_projector)
assert anchor==ref['start']['initial_sha'] and nonW==ref['start']['initial_nonW_sha'] and initialW==ref['start']['initial_W_sha']
# Reconstruct prior sufficient statistics in exact observation order from
# recorded real native event vectors, not synthetic features or new labels.
acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
for row in ref['train_capture']['rows']:
 assert row['split']=='train'
 for step in row['steps']:
  if not step['event']:continue
  t=torch.tensor(step['feature']['values'],dtype=torch.float32)
  assert data_sha256(t)==step['feature']['sha'],row['key']
  v=t.to(acc.gram);col=acc.ids.index(step['target'])
  acc.gram.addr_(v,v);acc.cross[:,col].add_(v);acc.counts[col]+=1
assert {int(k):int(v) for k,v in zip(labels,acc.counts.tolist())}=={int(k):v for k,v in ref['train_capture']['support'].items()}
acc.commit(loop);assert digest(c,True)==nonW
fit=digest(c);assert fit==ref['free']['fit_sha'],(fit,ref['free']['fit_sha'])
# Fixed targeted retrospective cohort: all previously observed late
# no-Mesh failures in the novelty panel plus same-family success controls.
# This is case/control mechanism localization, NOT a prevalence estimate.
with gzip.open(a.novelty,'rt') as f:nd={x['stage']:x for x in map(json.loads,f)}
assert nd['start']['prior_fit_sha']==fit and nd['start']['seed']==a.seed
all_old=[r for k in ('00','01','10','11') for r in nd['cell_'+k]['rows']]
fail=[r for r in all_old if r['finish']=='no_mesh_event' and r['committed_ids']]
success=[r for r in all_old if r['exact_eos']]
assert fail
selected=[];taken=set()
for r in fail:
 pool=[s for s in success if s['key'] not in taken and s['family']==r['family']]
 # Prefer same novelty cell, same template; deterministic key tie break.
 pool.sort(key=lambda s:(s['object_novel']!=r['object_novel'],s['question_novel']!=r['question_novel'],s['scene']!=r['scene'],s['key']))
 if not pool:raise RuntimeError('Insufficient same-family success controls')
 s=pool[0];taken.add(s['key'])
 selected.append(dict(r,cohort='late_failure',pair=r['key']));selected.append(dict(s,cohort='success_control',pair=r['key']))
rows=[{k:r[k] for k in ('key','family','scene','object_novel','question_novel','objects','swap','referent','prompt','target','cohort','pair')} for r in selected]
previous={r['prompt']:r for r in selected}
emit({'stage':'start','source_sha':a.source_sha,'seed':a.seed,'prior_fit_sha':fit,'exact_restored_prior_W_owner':True,'nonW_sha':nonW,'labels':labels,'eos':eos,'rows':rows,'prior_failures':len(fail),'caps':[0,1,2,4]})
orig=c._language_token_distribution
present_orig=c.life.present
def free(r,cache,cap):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3);obs=[];windows=[];position=[-1]
 with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
  def observed(q_vec,prefix,pos,*args,**kwargs):
   position[0]=int(pos)
   try:ret=orig(q_vec,prefix,pos,*args,**kwargs)
   finally:position[0]=-1
   token_ids,scores,out,_=ret
   event=bool(loop.last_spike_nonzero)
   assert list(token_ids)==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   obs.append({'pos':int(pos),'prefix':list(prefix),'event':event,'query':ev(q_vec),'feature':ev(loop.last_features),'scores':scores.detach().cpu().tolist(),'mesh_winners':int(sum(int(f.mesh_final_source.ge(0).sum()) for f in out.zone_event_frames))})
   return ret
  def observed_present(*args,**kwargs):
   out=present_orig(*args,**kwargs)
   frames=[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'zonal_spikes':int(f.spikes_by_zone.ne(0).sum()),'mesh_winners':int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None} for f in out.zone_event_frames]
   windows.append({'position':position[0],'frames':frames});return out
  assert '_language_token_distribution' not in vars(c) and 'present' not in vars(c.life);c._language_token_distribution=observed;c.life.present=observed_present
  try:
   g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=cap,query_preparation_mode='consistent')
   picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None]
   finish=g['generation_finish_reason']
   result={**r,'ids':c.encode_text(r['prompt']),'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-before,'observations':obs,'physical_windows':windows}
  finally:del c._language_token_distribution;del c.life.present
 assert int(c.chemistry.tick)==before
 result['wall_s']=time.perf_counter()-start;result['budget']=budget.report();assert result['budget']['accounting_valid'] and result['budget']['live_uncompressed_payload_bytes']==0
 assert obs and obs[0]['pos']==0
 if cap==1:
  prev=previous[r['prompt']]
  assert (result['committed_ids'],result['finish'],result['ticks'])==(prev['committed_ids'],prev['finish'],prev['ticks'])
 return result
with ExternalEvaluationBackupCache() as cache:
 for cap in (0,1,2,4):
  rr=[free(r,cache,cap) for r in rows];assert digest(c)==fit and digest(c,True)==nonW
  emit({'stage':f'cap_{cap}','rows':rr,'exact_restore':True,'fit_sha':fit,'nonW_exact':True})
emit({'stage':'summary','status':'completed','scope':'Retrospective failure-selected native case/control recovery opportunities, not unbiased population accuracy, no architecture or W change.'})
c.close()
