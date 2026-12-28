"""Actual native B teaching AFTER a bounded lexical A skill is acquired.
Explicit W-only A baseline, then real current native neuromodulator wave on
B, compare exact A retention and B acquisition. Diagnostic W-only swaps
on the same post-B physical owner, no production changes."""
import argparse,collections,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.app.data import TokenizedDialogPair
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(16,1024),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop;mesh=c.moe_cortex.synaptic_mesh
words={'A':('green','yellow'),'B':('orange','purple')}
ids={w:c.encode_text(w) for ws in words.values() for w in ws};assert all(len(v)==1 for v in ids.values())
ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
T={'A':{'train':['The cloth is {word}. Name its color.','A {word} lantern glows. Which color is it?'],'heldout':['A {word} ribbon flutters. State its color.','The glass is {word}. Which color is shown?']},'B':{'train':['The bead is {word}. Name its color.','A {word} banner hangs. Which color is it?'],'heldout':['A {word} kite flies. State its color.','The shell is {word}. Which color is shown?']}}
rows=[]
for fam,splits in T.items():
 for split,ts in splits.items():
  for i,t in enumerate(ts):
   for w in words[fam]:
    q=t.format(word=w);rows.append({'key':f'{fam}-{split}-{i}-{w}','family':fam,'split':split,'word':w,'target':ids[w],'prompt':q,'ids':c.encode_text(q)})
assert len(rows)==16
def components():
 return {'W_sha':data_sha256(loop.w_projector),'E_sha':data_sha256(loop.mesh_vector_encoder),'T_sha':data_sha256(loop.temporal_encoder),'mesh_sha':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),'core_weights_sha':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask) for k in ('w_ff','w_rec','w_fb')] for col in c.moe_cortex.columns]),'nonW_sha':digest(c,True),'full_sha':digest(c),'clock':int(c.chemistry.tick)}
anchor=digest(c);nonW=digest(c,True)
emit({'stage':'start','source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','seed':a.seed,'shape':[16,1024],'torch':torch.__version__,'labels':labels,'eos':eos,'rows':rows,'initial':components(),'recovery_eval':1,'training_recovery':0,'stock_language_full_window':bool(c.life.cfg.language_full_window)})
def capture(fam):
 acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');rr=[];before=digest(c)
 with ExternalEvaluationBackupCache() as cache:
  for r in rows:
   if r['family']!=fam or r['split']!='train':continue
   with c.evaluation_context(external_backup_cache=cache):
    c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
    q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
    steps=[]
    for pos,target in enumerate((r['target'],eos)):
     prefix=[] if pos==0 else [r['target']]
     out_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
     event=bool(c.last_token_evidence_trace[-1].get('mesh_event_available',False));assert out_ids==labels and torch.isfinite(scores).all();assert acc.observe(loop,target)==event
     steps.append({'pos':pos,'target':target,'event':event,'feature_sha':data_sha256(loop.last_features),'feature':loop.last_features.detach().cpu().tolist()})
    rr.append({'key':r['key'],'steps':steps})
 assert digest(c)==before and digest(c,True)==nonW
 emit({'stage':'capture_'+fam,'support':{int(k):int(v) for k,v in zip(labels,acc.counts.tolist())},'rows':rr,'exact_restore':True})
 return acc
def panel(stage,rs):
 before=digest(c);before_non=digest(c,True);rr=[]
 with ExternalEvaluationBackupCache() as cache:
  for r in rs:
   tick=int(c.chemistry.tick);budget=GenerationSnapshotBudget(1024**3)
   with c.evaluation_context(external_backup_cache=cache,generation_snapshot_budget=budget):
    g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1)
    picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None];finish=g['generation_finish_reason']
    rr.append({**r,'response':g['pure_weight_generated_response'],'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':int(c.chemistry.tick)-tick})
   assert int(c.chemistry.tick)==tick and budget.report()['accounting_valid'] and budget.report()['live_uncompressed_payload_bytes']==0
 assert digest(c)==before and digest(c,True)==before_non
 emit({'stage':stage,'rows':rr,'exact_restore':True,'components':components()});return rr
aa=capture('A')
if not all(aa.counts[labels.index(ids[w])]>0 for w in words['A']) or aa.counts[-1]==0:
 emit({'stage':'summary','status':'insufficient_A_teacher_support'});c.close();raise SystemExit(0)
aa.commit(loop,require_full_support=False);assert digest(c,True)==nonW
A_W=loop.w_projector.detach().clone();initial_A=panel('after_A',rows);learned={r['key'] for r in initial_A if r['family']=='A' and r['exact_eos']}
acquired_held=sum(r['key'] in learned and r['split']=='heldout' for r in initial_A if r['family']=='A')
if len(learned)<4 or acquired_held<1:
 emit({'stage':'summary','status':'insufficient_acquired_A_skill','native_A_exact':len(learned),'heldout':acquired_held});c.close();raise SystemExit(0)
# Frozen statistics on B before native training, for later diagnostic W
# replacement only. No B stats committed before the actual native wave.
bb=capture('B');joined=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');joined.gram.copy_(aa.gram+bb.gram);joined.cross.copy_(aa.cross+bb.cross);joined.counts.copy_(aa.counts+bb.counts)
if bool((joined.counts>0).all()):
 joined.commit(loop);AB_W=loop.w_projector.detach().clone();loop.w_projector.copy_(A_W);assert digest(c,True)==nonW
else:AB_W=None
# Enable actual native plasticity and call real wave on B-only 4 pairs.
c.learning_enabled=True;c.life.learning_enabled=True;loop.learning_enabled=True
before=components()
pairs=[TokenizedDialogPair(source_dataset='ask_to_test_original_lexical',stimulus_ids=r['ids'],response_ids=[r['target']],quality_reward_hint=1.0,split='train') for r in rows if r['family']=='B' and r['split']=='train']
result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus'))
after=components();assert list(loop.token_ids)==labels
def jsafe(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist() if x.numel()<=256 else {'shape':list(x.shape),'sha':data_sha256(x)}
 if isinstance(x,dict):return {str(k):jsafe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [jsafe(v) for v in x]
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x if x is None or isinstance(x,(int,float,str,bool)) else repr(type(x))
keys=('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','spiking_feature_nonzero_tokens','physiology_blocked_pairs','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','spiking_mesh_vector_encoder_applied_delta_norm_sum','spiking_temporal_encoder_applied_delta_norm_sum','synaptic_mesh_update_norm_sum','hippocampal_episodes_trained','pair_training_status_counts','pair_training_statuses')
emit({'stage':'native_B_train','before':before,'after':after,'training_receipt':{k:jsafe(result.get(k)) for k in keys},'physical_ticks':after['clock']-before['clock']})
native=panel('after_native_B',rows);postW=loop.w_projector.detach().clone();post=components();post_non=digest(c,True)
# Diagnostic causal readout-only swaps on identical post-native-B state.
loop.w_projector.copy_(A_W);assert digest(c,True)==post_non
old=panel('post_B_old_A_W_diagnostic',[r for r in rows if r['family']=='A'])
if AB_W is not None:
 loop.w_projector.copy_(AB_W);assert digest(c,True)==post_non
 cum=panel('post_B_precomputed_cumulative_W_diagnostic',rows)
else:cum=[]
loop.w_projector.copy_(postW);assert digest(c)==post['full_sha']
def ret(rs):
 by={r['key']:r for r in rs};return sum(by[k]['exact_eos'] for k in learned if k in by)
emit({'stage':'summary','status':'completed','acquired_A':len(learned),'acquired_A_heldout':acquired_held,'native_B_retained_A':ret(native),'restored_old_A_W_retained_A':ret(old),'precomputed_AB_W_retained_A':ret(cum) if cum else None,'post_native_W_restored':True,'scope':'Bounded long-color lexical copy/selection, genuine native B spiking+hippocampus learning after acquired A, diagnostic old/cumulative readout on fixed post-B owner, not generalized language or long-term endogenous memory.'})
c.close()
