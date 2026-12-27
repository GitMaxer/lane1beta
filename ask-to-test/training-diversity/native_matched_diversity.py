"""Matched-event budget × training diversity. Capture genuine native teacher
features once on exact frozen owner, then match per-label/position/family
credit counts across four deterministic subsets. Actual native free
generation on fully new scenes and question wrappers. No physiology training.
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
p.add_argument('--stage',choices=['capture','fit'],required=True)
p.add_argument('--receipt',type=Path)
p.add_argument('--source-sha',default='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(16,1024),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words={'A':('red','tan'),'B':('cat','dog')}
ids={w:c.encode_text(w) for vs in words.values() for w in vs}
assert all(len(x)==1 for x in ids.values())
ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
# Entirely new panel fixed before observation. 2 families ×2 scene types
# ×2 object pairs ×2 question forms ×2 assignments ×2 queried referents.
# Third object pair AND third question form reserved in each family/type.
T={
'A':[
 (('cap','pan'),('tin','pot'),('mat','rod'),'The {x} is {u}. The {y} is {v}. ','What color is the {q}?','State the color of the {q}.','Identify the color of the {q}.'),
 (('jacket','pocket'),('napkin','cushion'),('trumpet','sweater'),'The {x} is {u}. The {y} is {v}. ','Which color is the {q}?','Report the color of the {q}.','What is the color of the {q}?')],
'B':[
 (('yak','emu'),('ewe','rat'),('bat','fox'),'The {x} meets a {u}. The {y} meets a {v}. ','Which animal meets the {q}?','Name the animal that meets the {q}.','Which animal is encountered by the {q}?'),
 (('beaver','badger'),('otter','marten'),('llama','hamster'),'The {x} sees a {u}. The {y} sees a {v}. ','Which animal does the {q} see?','Name the animal the {q} sees.','Which animal is seen by the {q}?')]}
rows=[]
for fam,templates in T.items():
 for i,(obj0,obj1,obj2,scene,q0,q1,q2) in enumerate(templates):
  for o,q in ((0,0),(0,1),(1,0),(1,1),(2,2)):
   objs=(obj0,obj1,obj2)[o];question=(q0,q1,q2)[q]
   for swap in (0,1):
    vals=words[fam][::-1] if swap else words[fam]
    for referent,r in enumerate(objs):
     prompt=scene.format(x=objs[0],y=objs[1],u=vals[0],v=vals[1])+question.format(q=r)
     rows.append({'key':f'{fam}-{i}-{o}-{q}-{swap}-{referent}','family':fam,'scene':f'{fam}-{i}','object_variant':o,'question_variant':q,'swap':swap,'referent':referent,'prompt':prompt,'ids':c.encode_text(prompt),'target':ids[vals[referent]],'split':'heldout' if o==2 else 'train'})
assert len(rows)==80 and len({tuple(r['ids']) for r in rows})==80
train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout']
anchor=digest(c);nonW=digest(c,True);initialW=data_sha256(loop.w_projector);W0=loop.w_projector.detach().clone()
start={'stage':'start','source_sha':a.source_sha,'seed':a.seed,'shape':[16,1024],'torch':torch.__version__,'labels':labels,'eos':eos,'rows':rows,'initial_sha':anchor,'initial_nonW_sha':nonW,'initial_W_sha':initialW}
emit(start)
def capture(r,cache):
 before=int(c.chemistry.tick)
 with c.evaluation_context(external_backup_cache=cache):
  c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
  q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True,query_preparation_mode='consistent')
  c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
  steps=[]
  for pos,target in enumerate((r['target'],eos)):
   prefix=[] if pos==0 else [r['target']]
   token_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
   event=bool(c.last_token_evidence_trace[-1].get('mesh_event_available',False));assert token_ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   assert event==bool(loop.last_spike_nonzero)
   steps.append({'pos':pos,'target':target,'event':event,'feature':ev(loop.last_features),'pred':int(token_ids[int(scores.argmax())]) if event else None,'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'final_mesh_winners':int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None} for f in out.zone_event_frames]})
  result={**r,'query':ev(q),'steps':steps,'ticks':int(c.chemistry.tick)-before}
 assert int(c.chemistry.tick)==before;return result
if a.stage=='capture':
 records=[]
 with ExternalEvaluationBackupCache() as cache:
  for o,q in ((0,0),(0,1),(1,0),(1,1)):
   rr=[capture(r,cache) for r in train if r['object_variant']==o and r['question_variant']==q]
   assert digest(c)==anchor
   records.extend(rr);emit({'stage':f'capture_{o}{q}','rows':rr,'exact_restore':True})
 emit({'stage':'summary','status':'captured','teacher_total':sum(len(r['steps']) for r in records),'teacher_eventful':sum(v['event'] for r in records for v in r['steps']),'all_restored':digest(c)==anchor})
 c.close();raise SystemExit(0)

assert a.receipt is not None
d={x['stage']:x for x in map(json.loads,a.receipt.read_text().splitlines())};assert d['start']==start and d['summary']['all_restored']
captured=[r for cell in ('00','01','10','11') for r in d['capture_'+cell]['rows']]
assert len(captured)==64;assert all(r['split']=='train' for r in captured)
# Match per-family/position/label event budget across arms, including the preceding target identity at EOS.
# Repeat weighting means repeated credit to exact restored native feature,
# not claiming independent physical trials. Deterministic independent fixed
# ordering if any eventless position forces truncation; never fabricate one.
arms={'repeat':({(0,0)},4),'question':({(0,0),(0,1)},2),'object':({(0,0),(1,0)},2),'crossed':({(0,0),(0,1),(1,0),(1,1)},1)}
eligible={}
for name,(cells,reps) in arms.items():
 groups=collections.defaultdict(list)
 for r in captured:
  if (r['object_variant'],r['question_variant']) not in cells:continue
  for s in r['steps']:
   if not s['event']:continue
   slot=(r['family'],s['pos'],s['target'],r['target'] if s['pos']==1 else None)
   for rep in range(reps):groups[slot].append((r,s,rep))
 eligible[name]=groups
expected={(fam,0,ids[w],None) for fam,ws in words.items() for w in ws}|{(fam,1,eos,ids[w]) for fam,ws in words.items() for w in ws}
quota={slot:min(len(eligible[m].get(slot,[])) for m in arms) for slot in sorted(expected)}
emit({'stage':'matched_quota','quota':{str(k):v for k,v in quota.items()},'eligible':{m:{str(k):len(v) for k,v in gs.items()} for m,gs in eligible.items()},'total_per_arm':sum(quota.values()),'capture_sha256':hashlib.sha256(a.receipt.read_bytes()).hexdigest()})
if not all(quota.values()):
 emit({'stage':'summary','status':'insufficient_native_support'});c.close();raise SystemExit(0)
orig=c._language_token_distribution
def free(r,cache):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3);obs=[]
 with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
  def observed(q_vec,prefix,pos,*args,**kwargs):
   ret=orig(q_vec,prefix,pos,*args,**kwargs);token_ids,scores,out,_=ret
   assert list(token_ids)==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   obs.append({'pos':int(pos),'prefix':list(prefix),'event':bool(loop.last_spike_nonzero),'query':ev(q_vec),'feature':ev(loop.last_features),'scores':scores.detach().cpu().tolist()})
   return ret
  assert '_language_token_distribution' not in vars(c);c._language_token_distribution=observed
  try:
   g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,query_preparation_mode='consistent')
   picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None]
   finish=g['generation_finish_reason']
   result={**r,'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-before,'observations':obs}
  finally:del c._language_token_distribution
 assert int(c.chemistry.tick)==before;result['wall_s']=time.perf_counter()-start;result['budget']=budget.report();assert result['budget']['accounting_valid'] and result['budget']['live_uncompressed_payload_bytes']==0
 return result
# 8 original anchors (one short scene of each family) and 16 completely
# novel heldout cells; heldout never observed until free, no tuning.
anchors=[r for r in train if r['object_variant']==0 and r['question_variant']==0 and r['scene'].endswith('-0')]
test=anchors+held;assert len(anchors)==8 and len(held)==16
for name in arms:
 loop.w_projector.copy_(W0);assert digest(c)==anchor
 acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');selected=[]
 for slot,n in quota.items():
  gs=eligible[name][slot]
  # Hash fixed seed, row key, position and repetition, not observed score.
  order=sorted(gs,key=lambda x:hashlib.sha256(f'{a.seed}|{x[0]["key"]}|{x[1]["pos"]}|{x[2]}'.encode()).digest())
  for r,s,rep in order[:n]:
   t=torch.tensor(s['feature']['values'],dtype=torch.float32);assert data_sha256(t)==s['feature']['sha']
   v=t.to(acc.gram);col=acc.ids.index(s['target']);acc.gram.addr_(v,v);acc.cross[:,col].add_(v);acc.counts[col]+=1
   selected.append({'key':r['key'],'pos':s['pos'],'target':s['target'],'family':r['family'],'repeat_index':rep,'feature_sha':s['feature']['sha']})
 assert len(selected)==sum(quota.values());acc.commit(loop);assert digest(c,True)==nonW
 fit=digest(c);rr=[]
 with ExternalEvaluationBackupCache() as cache:
  for r in test:rr.append(free(r,cache))
 assert digest(c)==fit and digest(c,True)==nonW
 emit({'stage':name,'support':{int(k):int(v) for k,v in zip(labels,acc.counts.tolist())},'selected':selected,'unique_selected_rows':len({r['key'] for r in selected}),'fit_sha':fit,'rows':rr,'exact_restore':True,'nonW_exact':True})
emit({'stage':'summary','status':'completed','scope':'Matched event-count W-only readout learning, repeats from exact same frozen native feature not independent physiol trials, old anchors and wholly new object/question cells, same owner and scores. No production changes.'})
c.close()
