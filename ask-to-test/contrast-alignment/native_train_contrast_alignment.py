"""Train-only covariance penalties on existing native LocalProjector W.
Compare exact same matched crossed-diversity event credits, no change to
non-W representation. Independent new object/question holdout, predeclared
regularization strength and trace-matched isotropic comparator."""
import argparse,collections,gzip,json,hashlib,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--capture',type=Path,required=True)
p.add_argument('--fit-reference',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--source-sha',default='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
def read(path):
 with gzip.open(path,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
cap=read(a.capture);ref=read(a.fit_reference);st=cap['start'];assert st==ref['start'] and st['seed']==a.seed and st['source_sha']==a.source_sha and cap['summary']['all_restored'] and ref['crossed']['exact_restore']
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(16,1024),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words={'A':('red','tan'),'B':('cat','dog')};ids={w:c.encode_text(w)[0] for ws in words.values() for w in ws}
eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels==st['labels']
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
for r in st['rows']:assert c.encode_text(r['prompt'])==r['ids']
anchor=digest(c);nonW=digest(c,True);initialW=data_sha256(loop.w_projector);W0=loop.w_projector.detach().clone()
assert (anchor,nonW,initialW)==(st['initial_sha'],st['initial_nonW_sha'],st['initial_W_sha'])
captured={r['key']:r for cell in ('00','01','10','11') for r in cap['capture_'+cell]['rows']}
selected=ref['crossed']['selected'];base=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
features={};selected_content=[]
for r in selected:
 src=captured[r['key']];step=src['steps'][r['pos']];assert step['event'] and step['feature']['sha']==r['feature_sha'] and step['target']==r['target']
 t=torch.tensor(step['feature']['values'],dtype=torch.float32);assert data_sha256(t)==r['feature_sha']
 v=t.to(base.gram);col=base.ids.index(r['target']);base.gram.addr_(v,v);base.cross[:,col].add_(v);base.counts[col]+=1
 if r['pos']==0:
  assert r['key'] not in features;features[r['key']]=v;selected_content.append(src)
assert len(selected)==ref['matched_quota']['total_per_arm']
# Compute scene-contrast deviations only from complete crossed groups whose
# first positions were actually selected in this exact matched credit set.
groups=collections.defaultdict(dict)
for r in selected_content:
 groups[(r['family'],r['scene'],r['object_variant'],r['question_variant'])][r['swap'],r['referent']]=features[r['key']]
ds=collections.defaultdict(list)
for (fam,*_),g in groups.items():
 if len(g)==4:ds[fam].append(.5*(g[0,0]+g[1,1]-g[0,1]-g[1,0]))
Pcontrast=torch.zeros_like(base.gram);pairs=0
for fam,vs in ds.items():
 if len(vs)<2:continue
 m=torch.stack(vs).mean(0)
 for v in vs:Pcontrast.addr_(v-m,v-m);pairs+=1
assert pairs>0 and Pcontrast.trace()>0
Pcontrast/=pairs
# Same-target nuisance covariance from same selected first-position features.
groups2=collections.defaultdict(list)
for r in selected_content:groups2[r['target']].append(features[r['key']])
Pnuisance=torch.zeros_like(base.gram);n=0
for k,vs in groups2.items():
 m=torch.stack(vs).mean(0)
 for v in vs:Pnuisance.addr_(v-m,v-m);n+=1
assert n>0 and Pnuisance.trace()>0;Pnuisance/=n
# Fixed total additional PSD mass = 10% of train-only Gram trace in all
# nonbaseline arms. Same ridge/credit and exact original W initialization.
mass=float(base.gram.trace())*.1
penalties={'baseline':torch.zeros_like(base.gram),'isotropic':torch.eye(len(base.gram),dtype=base.gram.dtype)*(mass/len(base.gram)),'target_nuisance':Pnuisance*(mass/float(Pnuisance.trace())),'contrast_alignment':Pcontrast*(mass/float(Pcontrast.trace()))}
# Independent new reserved object pairs and third question style (none used
# in earlier train or heldout). Original two facts fixed relation.
T={
'A':[(('fan','pin'),'The {x} is {u}. The {y} is {v}. Which hue is assigned to the {q}?'),(('suitcase','helmet'),'The {x} is {u}. The {y} is {v}. Identify the color belonging to the {q}.')],
'B':[(('gnu','cod'),'The {x} meets a {u}. The {y} meets a {v}. What animal is met by the {q}?'),(('monkey','walrus'),'The {x} sees a {u}. The {y} sees a {v}. Identify the creature seen by the {q}.')]}
held=[]
for fam,ts in T.items():
 for i,(objs,t) in enumerate(ts):
  for swap in (0,1):
   vals=words[fam][::-1] if swap else words[fam]
   for referent,q in enumerate(objs):
    held.append({'key':f'new-{fam}-{i}-{swap}-{referent}','family':fam,'scene':f'new-{fam}-{i}','swap':swap,'referent':referent,'prompt':t.format(x=objs[0],y=objs[1],u=vals[0],v=vals[1],q=q),'target':ids[vals[referent]],'split':'heldout'})
assert len(held)==16 and len({r['prompt'] for r in held})==16
assert not {r['prompt'] for r in held}&{r['prompt'] for r in st['rows']}
anchors=[r for r in ref['crossed']['rows'] if r['split']=='train'];assert len(anchors)==8
# Only new prompts at evaluation; prior training filters/selection unchanged.
emit({'stage':'start','source_sha':a.source_sha,'seed':a.seed,'initial_sha':anchor,'nonW_sha':nonW,'prior_crossed_fit':ref['crossed']['fit_sha'],'matched_event_count':len(selected),'selected_content':len(selected_content),'complete_contrast_groups':{k:len(v) for k,v in ds.items()},'covariance_trace':float(base.gram.trace()),'penalty_mass':mass,'penalties':{k:{'trace':float(v.trace()),'sha':data_sha256(v)} for k,v in penalties.items()},'rows':held,'labels':labels,'eos':eos})
orig=c._language_token_distribution
def free(r,cache):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3);obs=[]
 # Preserve only original prompt/label metadata; prior anchors contain traces
 # from another arm; never feed them to generation.
 keep={k:r[k] for k in ('key','family','scene','swap','referent','prompt','target','split')}
 with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
  def observed(q_vec,prefix,pos,*args,**kwargs):
   ret=orig(q_vec,prefix,pos,*args,**kwargs);token_ids,scores,out,_=ret
   assert list(token_ids)==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
   obs.append({'pos':int(pos),'prefix':list(prefix),'event':bool(loop.last_spike_nonzero),'query':ev(q_vec),'feature':ev(loop.last_features),'scores':scores.detach().cpu().tolist()});return ret
  assert '_language_token_distribution' not in vars(c);c._language_token_distribution=observed
  try:
   g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,query_preparation_mode='consistent')
   picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None];finish=g['generation_finish_reason']
   result={**keep,'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-before,'observations':obs}
  finally:del c._language_token_distribution
 assert int(c.chemistry.tick)==before;result['wall_s']=time.perf_counter()-start;result['budget']=budget.report();assert result['budget']['accounting_valid'] and result['budget']['live_uncompressed_payload_bytes']==0
 return result
for arm,pen in penalties.items():
 loop.w_projector.copy_(W0);assert digest(c)==anchor
 acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
 acc.gram.copy_(base.gram+pen);acc.cross.copy_(base.cross);acc.counts.copy_(base.counts)
 acc.commit(loop);assert digest(c,True)==nonW
 fit=digest(c)
 if arm=='baseline':assert fit==ref['crossed']['fit_sha'],(fit,ref['crossed']['fit_sha'])
 rr=[]
 with ExternalEvaluationBackupCache() as cache:
  for r in anchors+held:rr.append(free(r,cache))
 assert digest(c)==fit and digest(c,True)==nonW
 emit({'stage':arm,'fit_sha':fit,'exact_restore':True,'nonW_exact':True,'rows':rr})
emit({'stage':'summary','status':'completed','scope':'Train-only readout covariance regularizers, matched selected native event credit, same physiology and 5-token readout, newly reserved whole scene/wording. Not learned native role physiology.'})
c.close()
