"""Existing native aligned-product onset architecture, learned train-only 64D
role axis and paired event transport from observed variants. Actual native teacher captures and free responses.
No prompt parser, external role lookup, answer ID input or production edit."""
import argparse,collections,gzip,json,hashlib,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.cognition.language.role_product import fit_ordered_basis,fit_product,role_product,validate_product,fit_transport,transport,validate_transport
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--capture',type=Path,required=True)
p.add_argument('--fit-reference',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--calibration',choices=['aligned'],default='aligned')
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
cap=read(a.capture);ref=read(a.fit_reference);st=cap['start'];assert st==ref['start'] and st['seed']==a.seed and st['source_sha']==a.source_sha
prior={r['key']:r for cell in ('00','01','10','11') for r in cap['capture_'+cell]['rows']}
selected=ref['crossed']['selected']
# Train-only paired alignment: canonical (0,0) scene rows vs the same
# physical role and assignment under alternate object/question stimuli.
# Neither answer IDs nor text enter fit_transport or fit_ordered_basis.
raw={}
for s in selected:
 if s['pos']!=0:continue
 r=prior[s['key']];feat=r['steps'][0]['feature'];t=torch.tensor(feat['values'],dtype=torch.float32);assert data_sha256(t)==feat['sha']
 raw[(r['scene'],r['swap'],r['referent'],r['object_variant'],r['question_variant'])]=t[:64]
canon=[];variants=[]
for k,v in sorted(raw.items()):
 scene,swap,referent,o,q=k
 if (o,q)==(0,0):continue
 u=raw.get((scene,swap,referent,0,0))
 if u is not None and u.norm()>0 and v.norm()>0:canon.append(u);variants.append(v)
canonical=torch.stack(canon);variant=torch.stack(variants)
correction=fit_transport(canonical,variant,.1);validate_transport(correction)
before_pair_distance=float((canonical-variant).norm(dim=1).mean())
aligned_variants=torch.stack([transport(u,correction) for u in variant])
after_pair_distance=float((canonical-aligned_variants).norm(dim=1).mean())
canonical_motion=float((canonical-torch.stack([transport(u,correction) for u in canonical])).abs().max())
# Ordered role calibration uses only the transformed physical onset vectors
# with independently specified first/second referent order.
g=collections.defaultdict(dict)
for (scene,swap,referent,o,q),v in raw.items():g[(scene,o,q,swap)][referent]=transport(v,correction)
pairs=torch.stack([torch.stack((v[0],v[1])) for k,v in sorted(g.items()) if set(v)=={0,1} and v[0].norm()>0 and v[1].norm()>0])
assert len(pairs)>=2
flat=pairs.reshape(-1,64)
basis,orientation=fit_ordered_basis(flat,.1);validate_product(basis)
signs=torch.tensor([1.,-1.],dtype=torch.float64).repeat(len(pairs))
train_role_scores=(flat.double()-basis["center"])@basis["axis"]*orientation
train_roles=int((train_role_scores*signs>0).sum())
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(16,1024),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words={'A':('red','tan'),'B':('cat','dog')};ids={w:c.encode_text(w)[0] for ws in words.values() for w in ws}
eos=int(c.eos_token_id);labels=list(ids.values())+[eos]
assert not loop.token_ids;loop.select_onset_code('aligned-product');loop.role_basis=basis;loop.event_correction=correction
loop.ensure_tokens(labels);assert list(loop.token_ids)==labels==st['labels']
initialW=data_sha256(loop.w_projector);assert initialW==st['initial_W_sha']
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
for r in st['rows']:assert c.encode_text(r['prompt'])==r['ids']
anchor=digest(c);nonW=digest(c,True)
emit({'stage':'start','source_sha':a.source_sha,'seed':a.seed,'calibration':a.calibration,'architecture':loop.architecture_id,'initial_W_sha':initialW,'role_basis_sha':data_sha256(basis),'event_correction_sha':data_sha256(correction),'event_correction':ev(correction),'paired_transport_count':len(canon),'train_pair_distance_before':before_pair_distance,'train_pair_distance_after':after_pair_distance,'canonical_motion_max':canonical_motion,'role_basis':{k:ev(v) for k,v in basis.items()},'orientation':float(orientation),'calibration_pairs':len(pairs),'train_role_signs_correct':train_roles,'train_role_signs_total':len(flat),'anchor_sha':anchor,'nonW_sha':nonW,'native_selected_credit_count':len(selected),'labels':labels,'eos':eos})
def capture(r,cache):
 before=int(c.chemistry.tick)
 with c.evaluation_context(external_backup_cache=cache):
  c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
  q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True,query_preparation_mode='consistent');c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
  steps=[]
  for pos,target in enumerate((r['target'],eos)):
   prefix=[] if pos==0 else [r['target']]
   token_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
   event=bool(c.last_token_evidence_trace[-1].get('mesh_event_available',False));assert token_ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all();assert event==bool(loop.last_spike_nonzero)
   actual=loop.last_features.detach().cpu().clone();before_step=prior[r['key']]['steps'][pos]
   v=torch.tensor(before_step['feature']['values'],dtype=torch.float32)
   if pos==0 and before_step['event']:
    v[384:512]=role_product(v[:64],basis)
    norm=v[384:512].norm()
    if norm>1e-6:v[384:512]=v[384:512]/norm
   steps.append({'pos':pos,'target':target,'event':event,'prior_event':before_step['event'],'feature':ev(actual),'reconstructed_feature_sha':data_sha256(v),'transform_exact':torch.equal(actual,v),'max_transform_diff':float((actual-v).abs().max()),'first64_prior_exact':torch.equal(actual[:64],v[:64])})
  result={**r,'steps':steps,'ticks':int(c.chemistry.tick)-before}
 assert int(c.chemistry.tick)==before;return result
captures={}
with ExternalEvaluationBackupCache() as cache:
 for cell in ((0,0),(0,1),(1,0),(1,1)):
  rows=[r for r in prior.values() if (r['object_variant'],r['question_variant'])==cell]
  rr=[capture(r,cache) for r in rows];captures.update({r['key']:r for r in rr});assert digest(c)==anchor
  emit({'stage':f'capture_{cell[0]}{cell[1]}','rows':rr,'exact_restore':True})
# Use exact selected native teacher positions and repetition list from
# prior crossed arm, but actual role-product mode features. No imputed
# event; if a selected source position disappeared, report incomplete.
acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
miss=[]
for r in selected:
 step=captures[r['key']]['steps'][r['pos']]
 if not step['event']:miss.append(r);continue
 t=torch.tensor(step['feature']['values'],dtype=torch.float32);assert data_sha256(t)==step['feature']['sha']
 v=t.to(acc.gram);col=acc.ids.index(r['target']);acc.gram.addr_(v,v);acc.cross[:,col].add_(v);acc.counts[col]+=1
emit({'stage':'support','selected':len(selected),'matched_available':len(selected)-len(miss),'missing':miss,'counts':acc.counts.tolist(),'transform_exact':sum(s['transform_exact'] for r in captures.values() for s in r['steps']),'transform_total':sum(len(r['steps']) for r in captures.values())})
if miss:
 emit({'stage':'summary','status':'matched_credit_failed'});c.close();raise SystemExit(0)
acc.commit(loop);assert digest(c,True)==nonW
fit=digest(c)
# Predeclared test exactly same newly reserved third-holdout set and original
# 8 training anchor prompts as matched contrast alignment baseline.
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
assert not {r['prompt'] for r in held}&{r['prompt'] for r in st['rows']}
anchors=[r for r in ref['crossed']['rows'] if r['split']=='train'];assert len(anchors)==8
orig=c._language_token_distribution
def free(r,cache):
 before=int(c.chemistry.tick);start=time.perf_counter();budget=GenerationSnapshotBudget(1024**3);obs=[]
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
rr=[]
with ExternalEvaluationBackupCache() as cache:
 for r in anchors+held:rr.append(free(r,cache))
assert digest(c)==fit and digest(c,True)==nonW
emit({'stage':'free','fit_sha':fit,'exact_restore':True,'nonW_exact':True,'rows':rr})
emit({'stage':'summary','status':'completed','scope':'Native aligned-product mode, real train-only paired event transport and ordered role basis, matched actual teaching positions, new full scene/wording free generation. Role-product-only feature transform is a comparator, not an equivalence oracle for aligned mode.'})
c.close()
