"""Real native online learning, A->B retention, bounded original lexical panel.
Three arms: main stock, candidate stock, candidate opt-in bundle. No master/checkpoint.
All training uses genuine train_wave_with_neuromodulator_reward and native decoder.
"""
import argparse,base64,gzip,collections,dataclasses,inspect,json,random,textwrap,time,types,statistics
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism import trainer_handoff as th
from ziwago.core.synapse import GenesisSynapse
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);p.add_argument('--arm',choices=['main_stock','candidate_stock','bundle'],required=True);p.add_argument('--repeats',type=int,default=1);p.add_argument('--panel',choices=['full','mini'],default='full');a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def emit(row):
 raw=json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode();print(json.dumps({'stage':row['stage'],'encoding':'gzip+base64','data':base64.b64encode(gzip.compress(raw,mtime=0)).decode()}),flush=True)
def dig(x):return th.data_sha256(x)
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device);loop=c.spiking_language_loop;mesh=c.moe_cortex.synaptic_mesh
labels=['red','blue','green','yellow'];token={s:c.encode_text(s)[0] for s in labels};assert all(len(c.encode_text(s))==1 for s in labels);eos=int(c.eos_token_id);loop.ensure_tokens(list(token.values())+[eos]);c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
A=[('lantern','red'),('cup','blue'),('stone','red'),('leaf','blue')];B=[('drum','green'),('kite','yellow'),('boat','green'),('bell','yellow')]
if a.panel=='mini':A=A[:2];B=B[:2]
def panel(family,items):
 return [{'key':family+'-'+obj+'-'+split,'family':family,'split':split,'prompt':f'What color is the {obj}?' if split=='train' else f'Name the color of the {obj}.','expected':label,'target':token[label]} for obj,label in items for split in ('train','heldout')]
rows=panel('A',A)+panel('B',B);assert len({tuple(c.encode_text(r['prompt'])) for r in rows})==len(rows)
initial_W=dig(loop.w_projector);initial_mesh=dig((mesh.zone_connection_weights,mesh.recurrent_connection_weights));initial_state=dig(c.export_runtime_state(reuse_tensors=True,versions={}))
emit({'stage':'start','arm':a.arm,'device':a.device,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'runtime_source_sha256':th.runtime_source_sha256(),'physics_core_sha256':th.physics_core_sha256() if hasattr(th,'physics_core_sha256') else None,'initial_W_sha':initial_W,'initial_mesh_sha':initial_mesh,'initial_state_sha':initial_state,'rows':rows,'repeats':a.repeats,'panel':a.panel})
if a.arm=='bundle':
 loop.logit_scale=8.0;loop.adaptive_logit_scale_enabled=True;loop.router_credit_mode='zone_addressed';loop.encoder_optimizer='rmsprop'
 mesh.nonstructural_update_mode='exponentiated';mesh.competition_mode='coincidence_top2';mesh.coincidence_gain=.25;mesh.integration_mode='gated_blend';mesh.timescale_banks=(.35,.65,.85,.96)
 c.chemistry.physiology_cfg.plasticity_deadzone_mode='smooth_pressure';c.chemistry.physiology_cfg.plasticity_pressure_taper=.10
 if c.life.volume is not None:c.life.volume.ltp_field_mode='hill'
emit({'stage':'flags','logit_scale':float(getattr(loop,'logit_scale',1.0)),'adaptive_scale':bool(getattr(loop,'adaptive_logit_scale_enabled',False)),'router_credit_mode':getattr(loop,'router_credit_mode','mean'),'encoder_optimizer':getattr(loop,'encoder_optimizer','sgd'),'mesh_update':getattr(mesh,'nonstructural_update_mode','row_reject'),'competition':getattr(mesh,'competition_mode','wta'),'integration':getattr(mesh,'integration_mode','max'),'banks':getattr(mesh,'timescale_banks',None),'volume_ltp':getattr(c.life.volume,'ltp_field_mode','peak_normalized') if c.life.volume is not None else 'volume_not_allocated','deadzone':getattr(c.chemistry.physiology_cfg,'plasticity_deadzone_mode','hard_threshold'),'min_fan_in':'bundle: disposable owner-scoped wrapper enforces min_fan_in=1 if native structural_plasticity actually called; no pruning forced; stock unchanged'})
# Observe actual native event and chemistry receipts while training; transient wrapper only.
def train(family,stage):
 metrics={'awake_samples':0,'awake_zero_fmod_samples':0,'frames':0,'silent_mesh_ticks':0,'final_mesh_active_fraction':[],'burst_zone_ticks':0,'mesh_learn_calls':0,'row_reject_would_prune_count':0,'counterfactual_additive_would_prune_count':0,'structural_calls':0,'structural_min_fan_in_enforced_calls':0}
 orig_adv=c.chemistry.advance;orig_present=c.life.present;orig_learn=mesh.learn
 def advance(*args,**kwargs):
  out=orig_adv(*args,**kwargs)
  if c.chemistry.phase=='awake':metrics['awake_samples']+=1;metrics['awake_zero_fmod_samples']+=int(float(out.get('f_mod',-1))==0.0)
  return out
 def present(*args,**kwargs):
  out=orig_present(*args,**kwargs)
  for f in out.zone_event_frames:
   m=f.mesh_final_source;metrics['frames']+=1;metrics['silent_mesh_ticks']+=int(not bool((m>=0).any()));metrics['final_mesh_active_fraction'].append(float((m>=0).float().mean()));metrics['burst_zone_ticks']+=int(any(float(f.spikes_by_zone[j].ne(0).float().mean())>.5 for j in f.active_zone_ids))
  return out
 # Exact original source with an observational count inserted at inner row-update boundary.
 # Main's method differs, so do not edit an unknown body; mark unavailable there.
 fn=type(mesh).learn;src=textwrap.dedent(inspect.getsource(fn));needle='if update_mode == "row_reject":';patched=False
 if src.count(needle)==1 and a.arm!='main_stock':
  def row_observer(before,update,update_mode):
   count=int(((before>0)&((before+update).clamp(0,1)<=0)).any(dim=-1).sum());metrics['counterfactual_additive_would_prune_count']+=count
   if update_mode=='row_reject':metrics['row_reject_would_prune_count']+=count
  repl='row_observer(before, update, update_mode)\n        '+needle;g=dict(inspect.unwrap(fn).__globals__);g['row_observer']=row_observer;exec(compile(src.replace(needle,repl),'<observation-only row count>','exec'),g);observed=types.MethodType(g[fn.__name__],mesh);patched=True
 elif a.arm=='main_stock' and src.count('proposed = torch.where(would_prune, before, proposed)')==1:
  def row_observer(before,update,update_mode):
   count=int(((before>0)&((before+update).clamp(0,1)<=0)).any(dim=-1).sum());metrics['counterfactual_additive_would_prune_count']+=count;metrics['row_reject_would_prune_count']+=count
  n='proposed = torch.where(would_prune, before, proposed)';g=dict(inspect.unwrap(fn).__globals__);g['row_observer']=row_observer;exec(compile(src.replace(n,'row_observer(before, update, "row_reject")\n        '+n),'<observation-only main row count>','exec'),g);observed=types.MethodType(g[fn.__name__],mesh);patched=True
 else:observed=orig_learn;metrics['row_reject_would_prune_count']=None;metrics['counterfactual_additive_would_prune_count']=None
 def learn(*args,**kwargs):metrics['mesh_learn_calls']+=1;return observed(*args,**kwargs)
 c.chemistry.advance=advance;c.life.present=present;mesh.learn=learn
 syns=[];seen=set();structural_wrappers=[]
 def walk(obj):
  if id(obj) in seen:return
  seen.add(id(obj))
  if isinstance(obj,GenesisSynapse):syns.append(obj);return
  if isinstance(obj,dict):
   for v in obj.values():walk(v)
  elif isinstance(obj,(list,tuple)):
   for v in obj:walk(v)
  elif hasattr(obj,'__dict__') and type(obj).__module__.startswith('ziwago.'):
   for v in vars(obj).values():walk(v)
 for col in c.moe_cortex.columns:walk(col)
 for syn in syns:
  old=syn.structural_plasticity; had='structural_plasticity' in vars(syn);old_attr=vars(syn).get('structural_plasticity')
  def call(*args,_old=old,**kwargs):
   metrics['structural_calls']+=1
   if a.arm=='bundle':kwargs['min_fan_in']=max(1,int(kwargs.get('min_fan_in',0)));metrics['structural_min_fan_in_enforced_calls']+=1
   return _old(*args,**kwargs)
  syn.structural_plasticity=call;structural_wrappers.append((syn,had,old_attr))
 results=[];tick0=int(c.chemistry.tick);before=dig(loop.w_projector)
 try:
  for rep in range(a.repeats):
   pairs=[TokenizedDialogPair(source_dataset='ask_to_test_public_synthetic',stimulus_ids=c.encode_text(r['prompt']),response_ids=c.encode_text(r['expected']),quality_reward_hint=1.0,split='train') for r in rows if r['family']==family and r['split']=='train']
   result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=stage*10+rep+1,training_modules=('spiking','hippocampus'))
   keys=('pairs','tokens','tokens_trained','spiking_token_updates','physiology_blocked_pairs','spiking_mesh_winner_tokens','spiking_eventless_tokens','pair_training_status_counts','pair_training_statuses')
   # Keep essential actual receipt fields, avoid unbounded trace payload.
   results.append({k:result.get(k) for k in keys if k!='pair_training_statuses'})
 finally:
  del c.chemistry.advance;del c.life.present;del mesh.learn
  for syn,had,old in structural_wrappers:
   if had:syn.structural_plasticity=old
   else:del syn.structural_plasticity
 rates=metrics.pop('final_mesh_active_fraction');metrics['mean_final_mesh_active_fraction']=statistics.mean(rates) if rates else None;metrics['last_4_tick_active_fraction']=statistics.mean(rates[-4:]) if rates else None
 return {'stage':'train','family':family,'actual_physical_ticks':int(c.chemistry.tick)-tick0,'W_changed':before!=dig(loop.w_projector),'results':results,'telemetry':metrics,'row_observer_active':patched}

def evaluate(stage):
 out=[];selected_rows=[r for r in rows if not (a.panel=='mini' and stage=='after_A') or r['family']=='A'];before=dig(c.export_runtime_state(reuse_tensors=True,versions={}))
 with ExternalEvaluationBackupCache() as cache:
  for r in selected_rows:
   t0=int(c.chemistry.tick)
   with c.evaluation_context(external_backup_cache=cache):
    g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0)
    ids=[x['decision']['selected_token_id'] for x in c.last_token_evidence_trace if x.get('decision',{}).get('committed') and x['decision'].get('selected_token_id') is not None]
    rec={'key':r['key'],'family':r['family'],'split':r['split'],'target':r['target'],'response':g['pure_weight_generated_response'],'finish':g['generation_finish_reason'],'ids':ids,'first_correct':bool(ids and ids[0]==r['target']),'exact_eos':ids==[r['target'],eos] and g['generation_finish_reason']=='learned_eos','ticks':int(c.chemistry.tick)-t0}
    try:
     from tools.probes.eos_diagnostics import diagnose_eos
     rec['eos_diagnosis']=diagnose_eos(g,{(r['target'],)},eos,rec['ticks'])
    except ImportError:rec['eos_diagnosis']='not available at this SHA'
    except Exception as e:rec['eos_diagnosis_error']=type(e).__name__+': '+str(e)
    out.append(rec)
   assert int(c.chemistry.tick)==t0
 after=dig(c.export_runtime_state(reuse_tensors=True,versions={}));assert after==before
 groups={}
 for family in ('A','B'):
  for split in ('train','heldout'):
   rr=[x for x in out if x['family']==family and x['split']==split];groups[family+'_'+split]={'attempts':len(rr),'first_correct':sum(x['first_correct'] for x in rr),'exact_eos':sum(x['exact_eos'] for x in rr),'finish':dict(collections.Counter(x['finish'] for x in rr)),'physical_ticks':sum(x['ticks'] for x in rr)}
 return {'stage':stage,'rows':out,'aggregate':groups,'exact_runtime_restore':True}
pre=evaluate('pre');emit(pre)
tA=train('A',1);emit(tA);afterA=evaluate('after_A');emit(afterA)
tB=train('B',2);emit(tB);afterB=evaluate('after_B');emit(afterB)
aA={r['key']:r for r in afterA['rows'] if r['family']=='A'};aB={r['key']:r for r in afterB['rows'] if r['family']=='A'};out={'stage':'summary','arm':a.arm,'pre':pre['aggregate'],'after_A':afterA['aggregate'],'after_B':afterB['aggregate'],'protected_A_exact_after_A':sum(r['exact_eos'] for r in aA.values()),'protected_A_exact_retained_after_B':sum(r['exact_eos'] and aB[k]['exact_eos'] for k,r in aA.items()),'W_final_sha':dig(loop.w_projector),'peak_cuda_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,'limits':'5 actual BPE output candidates, original lexical synthetic supervised pairs, independent read-only free generation, A->B retention only for acquired exact A cases, no production checkpoint or full-vocabulary G3'};emit(out);c.close()
