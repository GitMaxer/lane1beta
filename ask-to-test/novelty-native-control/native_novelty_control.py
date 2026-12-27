"""Frozen EXACT prior native W/owner, crossed novelty of object identity and
question wording, 4-cell assignment/referent per scene. No training on new
prompts. Observe actual native free distribution/first feature and score."""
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
p.add_argument('--source-sha',default='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
with gzip.open(a.reference,'rt') as f:ref={x['stage']:x for x in map(json.loads,f)}
assert ref['start']['mode']=='native' and ref['start']['seed']==a.seed and ref['start']['source_sha']==a.source_sha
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
# Novel objects/wrappers fixed before evaluating any new prompt. New wording
# changes only the question; same two scene statements, assignment and entity
# types; new objects distinct from prior train AND heldout; no query answers.
T={
'A':[
 (('jar','box'),('mug','pot'),'The {x} is {u}. The {y} is {v}. ','What color is the {q}?','Name the color of the {q}.'),
 (('bottle','basket'),('carpet','pillow'),'The {x} is {u}. The {y} is {v}. ','Report the color of the {q}.','What is the color of the {q}?')],
'B':[
 (('elk','hen'),('ape','pig'),'The {x} meets a {u}. The {y} meets a {v}. ','Which animal meets the {q}?','Name the animal that meets the {q}.'),
 (('horse','rabbit'),('giraffe','zebra'),'The {x} sees a {u}. The {y} sees a {v}. ','Name the animal the {q} sees.','Which animal does the {q} see?')]}
rows=[]
for fam,templates in T.items():
 for i,(old,new,scene,qold,qnew) in enumerate(templates):
  for nov_o in (0,1):
   for nov_q in (0,1):
    objs=new if nov_o else old;question=qnew if nov_q else qold
    for swap in (0,1):
     vals=words[fam][::-1] if swap else words[fam]
     for referent,q in enumerate(objs):
      prompt=scene.format(x=objs[0],y=objs[1],u=vals[0],v=vals[1])+question.format(q=q)
      rows.append({'key':f'{fam}-{i}-{nov_o}-{nov_q}-{swap}-{referent}','family':fam,'scene':f'{fam}-{i}','object_novel':nov_o,'question_novel':nov_q,'objects':objs,'swap':swap,'referent':referent,'prompt':prompt,'target':ids[vals[referent]]})
assert len(rows)==64 and len({r['prompt'] for r in rows})==64
# Baseline prompts exactly prior training; other groups all new.
train_by_prompt={r['prompt']:r for r in ref['start']['rows'] if r['split']=='train'}
prior_all={r['prompt'] for r in ref['start']['rows']}
for r in rows:
 if not r['object_novel'] and not r['question_novel']:
  assert train_by_prompt[r['prompt']]['target']==r['target']
 else:assert r['prompt'] not in prior_all
emit({'stage':'start','query_mode':'native','source_sha':a.source_sha,'seed':a.seed,'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),'initial_sha':anchor,'prior_fit_sha':fit,'exact_restored_prior_W_owner':True,'nonW_sha':nonW,'labels':labels,'eos':eos,'rows':rows})
orig=c._language_token_distribution
previous={r['prompt']:r for r in ref['free']['rows'] if r['split']=='train'}
def free(r,cache):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3);obs=[]
 with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
  def observed(q_vec,prefix,pos,*args,**kwargs):
   ret=orig(q_vec,prefix,pos,*args,**kwargs)
   token_ids,scores,out,_=ret
   event=bool(loop.last_spike_nonzero)
   assert list(token_ids)==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   obs.append({'pos':int(pos),'prefix':list(prefix),'event':event,'query':ev(q_vec),'feature':ev(loop.last_features),'scores':scores.detach().cpu().tolist(),'mesh_winners':int(sum(int(f.mesh_final_source.ge(0).sum()) for f in out.zone_event_frames))})
   return ret
  assert '_language_token_distribution' not in vars(c);c._language_token_distribution=observed
  try:
   g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,query_preparation_mode='native')
   picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None]
   finish=g['generation_finish_reason']
   result={**r,'ids':c.encode_text(r['prompt']),'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-before,'observations':obs}
  finally:del c._language_token_distribution
 assert int(c.chemistry.tick)==before
 result['wall_s']=time.perf_counter()-start;result['budget']=budget.report();assert result['budget']['accounting_valid'] and result['budget']['live_uncompressed_payload_bytes']==0
 assert obs and obs[0]['pos']==0
 if r['prompt'] in previous:
  prev=previous[r['prompt']]
  assert (result['committed_ids'],result['finish'],result['ticks'])==(prev['committed_ids'],prev['finish'],prev['ticks'])
 return result
rr=[]
# All conditions matched, capture actual native distributions in free path.
# Emit each batch immediately for guard-limited partial receipts.
with ExternalEvaluationBackupCache() as cache:
 for nov_o in (0,1):
  for nov_q in (0,1):
   group=[r for r in rows if r['object_novel']==nov_o and r['question_novel']==nov_q]
   outs=[free(r,cache) for r in group];assert digest(c)==fit and digest(c,True)==nonW;rr.extend(outs)
   emit({'stage':f'cell_{nov_o}{nov_q}','rows':outs,'exact_restore':True,'fit_sha':fit,'nonW_exact':True})
emit({'stage':'summary','status':'completed','scope':'Native-stock control; no refit; exact prior native W and owner reconstructed from prior genuine teacher statistics; native free response distributions; crossed object/question novelty, all other scene words unchanged. No general language claim.'})
c.close()
