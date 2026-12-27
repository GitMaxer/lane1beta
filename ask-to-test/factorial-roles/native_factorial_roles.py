"""Balanced crossed assignment × queried referent, fully held-out scenes.
Actual latest native Flat, native teacher events and actual greedy output.
Train W only; no answer rules, no model/checkpoint/data imports.
"""
import argparse,collections,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--query-mode',choices=['native','consistent'],required=True)
p.add_argument('--source-sha',default='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844')
p.add_argument('--zones',type=int,default=16)
p.add_argument('--width',type=int,default=1024)
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x): print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words={'A':('red','tan'),'B':('cat','dog')}
ids={w:c.encode_text(w) for vs in words.values() for w in vs}
assert all(len(x)==1 for x in ids.values()) and len({x[0] for x in ids.values()})==4
ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
# Fixed before observation. Every owner pair appears with both assignments
# and every referent. Entire new object pairs and wording in heldout.
T={
'A':{
 'train':[('short',('jar','box'),'The {x} is {u}. The {y} is {v}. What color is the {q}?'),('long',('bottle','basket'),'The {x} is {u}. The {y} is {v}. Report the color of the {q}.')],
 'heldout':[('short',('peg','bag'),'A {u} {x} and a {v} {y} are on the table. Which color is the {q}?'),('long',('curtain','blanket'),'One {x} is {u}; one {y} is {v}. Name the color of the {q}.')]},
'B':{
 'train':[('short',('elk','hen'),'The {x} meets a {u}. The {y} meets a {v}. Which animal meets the {q}?'),('long',('horse','rabbit'),'The {x} sees a {u}. The {y} sees a {v}. Name the animal the {q} sees.')],
 'heldout':[('short',('ram','cow'),'A {u} sits beside the {x}. A {v} sits beside the {y}. Which animal is beside the {q}?'),('long',('donkey','turtle'),'The {x} visits a {u}; the {y} visits a {v}. Which animal does the {q} visit?')]}}
rows=[]
for fam,splits in T.items():
 for split,scenes in splits.items():
  for i,(kind,objects,template) in enumerate(scenes):
   for swap in (0,1):
    values=words[fam][::-1] if swap else words[fam]
    for referent,q in enumerate(objects):
     prompt=template.format(x=objects[0],y=objects[1],u=values[0],v=values[1],q=q)
     rows.append({'key':f'{fam}-{split}-{i}-{swap}-{referent}','family':fam,'split':split,'scene':f'{fam}-{split}-{i}','kind':kind,'objects':objects,'swap':swap,'referent':referent,'prompt':prompt,'ids':c.encode_text(prompt),'target':ids[values[referent]]})
assert len(rows)==32 and len({tuple(r['ids']) for r in rows})==32
for scene in {r['scene'] for r in rows}:
 rr=[r for r in rows if r['scene']==scene];assert len(rr)==4 and sorted(collections.Counter(r['target'] for r in rr).values())==[2,2]
anchor=digest(c);nonW=digest(c,True);initialW=data_sha256(loop.w_projector)
emit({'stage':'start','source_sha':a.source_sha,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'mode':a.query_mode,'initial_sha':anchor,'initial_nonW_sha':nonW,'initial_W_sha':initialW,'labels':labels,'output_ids':ids,'eos':eos,'rows':rows})
def feature_teacher(r,cache,acc):
 before=int(c.chemistry.tick)
 with c.evaluation_context(external_backup_cache=cache):
  c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
  q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True,query_preparation_mode=a.query_mode)
  c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
  steps=[]
  for pos,target in enumerate((r['target'],eos)):
   prefix=[] if pos==0 else [r['target']]
   token_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
   event=bool(c.last_token_evidence_trace[-1].get('mesh_event_available',False));assert token_ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   if acc is not None:assert acc.observe(loop,target)==event
   steps.append({'pos':pos,'target':target,'event':event,'pred_untrained':int(token_ids[int(scores.argmax())]) if event else None,'feature':ev(loop.last_features),'presented':ev(out.presented_input),'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'zonal':int(f.spikes_by_zone.ne(0).sum()),'final_mesh_winners':int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None} for f in out.zone_event_frames]})
  result={**r,'raw':ev(raw),'poles':[ev(p) for p in poles],'query':ev(q),'bindings':bind,'steps':steps,'ticks':int(c.chemistry.tick)-before}
 assert int(c.chemistry.tick)==before;return result
def free(r,cache):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3)
 with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
  g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,query_preparation_mode=a.query_mode)
  picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None]
  finish=g['generation_finish_reason'];result={**r,'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-before}
 assert int(c.chemistry.tick)==before;result['wall_s']=time.perf_counter()-start;result['budget']=budget.report();assert result['budget']['accounting_valid'] and result['budget']['live_uncompressed_payload_bytes']==0
 return result
acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
training=[r for r in rows if r['split']=='train'];heldout=[r for r in rows if r['split']=='heldout']
captured=[]
with ExternalEvaluationBackupCache() as cache:
 for r in training:captured.append(feature_teacher(r,cache,acc))
assert digest(c)==anchor
support={int(k):int(v) for k,v in zip(labels,acc.counts.tolist())}
emit({'stage':'train_capture','support':support,'rows':captured,'anchor_exact':True})
# Observe heldout features before fit without using those rows in the fit.
# The report is emitted before any fit and training statistics are not changed.
held=[]
with ExternalEvaluationBackupCache() as cache:
 for r in heldout:held.append(feature_teacher(r,cache,None))
assert digest(c)==anchor
emit({'stage':'heldout_readonly_capture','rows':held,'anchor_exact':True})
if not all(support.values()):
 emit({'stage':'summary','status':'insufficient_native_support','support':support});c.close();raise SystemExit(0)
acc.commit(loop);assert digest(c,True)==nonW
fit_sha=digest(c);rr=[]
with ExternalEvaluationBackupCache() as cache:
 for r in rows:rr.append(free(r,cache))
assert digest(c)==fit_sha and digest(c,True)==nonW
def summarize(rs):
 groups=collections.defaultdict(list)
 for r in rs:groups[r['scene']].append(r)
 q={k:{'exact':sum(r['exact_eos'] for r in v),'n':len(v),'all_four':all(r['exact_eos'] for r in v),'assignment_flip_both':sum(all(r['exact_eos'] for r in v if r['referent']==ref) for ref in (0,1)),'referent_flip_both':sum(all(r['exact_eos'] for r in v if r['swap']==sw) for sw in (0,1))} for k,v in groups.items()}
 return {'n':len(rs),'exact_eos':sum(r['exact_eos'] for r in rs),'first_correct':sum(r['first_correct'] for r in rs),'finish':dict(collections.Counter(r['finish'] for r in rs)),'all_four_scenes':sum(x['all_four'] for x in q.values()),'scenes':len(q),'assignment_flip_both':sum(x['assignment_flip_both'] for x in q.values()),'referent_flip_both':sum(x['referent_flip_both'] for x in q.values()),'scene_detail':q}
emit({'stage':'free','rows':rr,'exact_restore':True,'fit_sha':fit_sha,'nonW_exact':True,'aggregate':{split:summarize([r for r in rr if r['split']==split]) for split in ('train','heldout')}})
emit({'stage':'summary','status':'completed','scope':'W-only acquisition, original two-family factorial panel, 5 output IDs, native stock or consistent; no full-vocabulary/general language/physiological plasticity claim'})
c.close()
