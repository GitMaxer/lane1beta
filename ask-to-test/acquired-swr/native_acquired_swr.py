"""Actual resident A store + full-vocab acquired A, matched isolated native replay.
Sham=read-only actual native selection; intervention=actual native apical writer.
Then identical real B teaching, test free A/B. No physical sleep or W masking.
"""
import argparse,dataclasses,json,random,tempfile
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import panel,capture,free,training_arrays,sphere_competitor_fit,check_vocab
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def jsafe(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist() if x.numel()<=256 else {'shape':list(x.shape),'sha':data_sha256(x)}
 if isinstance(x,dict):return {str(k):jsafe(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [jsafe(v)for v in x]
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x if x is None or isinstance(x,(int,float,str,bool)) else repr(type(x))
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
cases,color_ids=panel(c,size='tiny');cases=[r for r in cases if r.family in ('A','B')];loop=c.spiking_language_loop;mesh=c.moe_cortex.synaptic_mesh
ids=tuple(range(50257));assert set(c._id_to_token_raw)==set(ids);loop.ensure_tokens(ids);check_vocab(c,ids)
c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
def learning(on):
 c.learning_enabled=on;c.life.learning_enabled=on;loop.learning_enabled=on
def components():
 h=c.life.hippo.episodic
 return {'W_sha':data_sha256(loop.w_projector),'E_sha':data_sha256(loop.mesh_vector_encoder),'T_sha':data_sha256(loop.temporal_encoder),
 'mesh_sha':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),
 'ep_bank_sha':data_sha256(h.episodes),'ep_count':len(h.episodes),'swr_sequence_sha':data_sha256(h.w_ca3_seq),'swr_apical_sha':data_sha256(c.dendritic_plateau_readout.w_swr_dend_out),
 'hippo_rng_sha':data_sha256(h._rng.get_state()),'nonW_sha':digest(c,True),'full_sha':digest(c),'clock':int(c.chemistry.tick),'vocab_count':len(loop.token_ids)}
def pairset(family):
 return [TokenizedDialogPair(source_dataset='ask_to_test_acquired_swr_original_lexical',stimulus_ids=c.encode_text(r.prompt),response_ids=[r.target],quality_reward_hint=1.0,split='train')for r in cases if r.family==family and r.split=='train']
def eval_all(stage):
 before=components();rr=[]
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:rr.append(free(c,case,ids,cache,recovery=1,release=True,max_tokens=3))
 assert components()==before
 emit({'stage':stage,'rows':rr,'exact_restore':True,'components':before});return rr
def train(family,modules,wave):
 before=components()
 result=c.train_wave_with_neuromodulator_reward(pairset(family),wave_idx=wave,training_modules=modules)
 post=components();keys=('pairs','tokens','tokens_trained','spiking_token_updates','spiking_eventless_tokens','spiking_mesh_winner_tokens','spiking_readout_applied_delta_norm_sum','hippocampal_episodes_trained','hippocampal_episode_store_attempts','dendritic_pairs_trained','pair_training_status_counts','pair_training_statuses')
 return {'before':before,'after':post,'actual_ticks':post['clock']-before['clock'],'train_receipt':{k:jsafe(result.get(k))for k in keys}}
learning(True);emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'seed':a.seed,'actual_vocab':len(ids),'cases':[dataclasses.asdict(r)for r in cases],'initial':components()})
# Existing actual native A hippocampal+dendritic training first, not SLL CE W updates.
store=train('A',('hippocampus','dendritic'),1);emit({'stage':'actual_A_store',**store})
assert store['after']['W_sha']==store['before']['W_sha'] and store['train_receipt']['spiking_token_updates']==0
if store['after']['ep_count']<1 or store['train_receipt']['hippocampal_episodes_trained']<1:
 emit({'stage':'summary','status':'insufficient_native_A_episodes'});c.close();raise SystemExit(0)
learning(False);nonW=digest(c,True);initialW=loop.w_projector.detach().clone()
with ExternalEvaluationBackupCache() as cache:captures=[capture(c,r,ids,cache,recovery=1,release=True)for r in cases if r.family=='A' and r.split=='train']
assert digest(c,True)==nonW
emit({'stage':'capture_A','rows':[r[2]for r in captures],'events':sum(len(r[1])for r in captures),'exact_restore':True})
x,y=training_arrays(captures);w,support,detail=sphere_competitor_fit(initialW,x,y,ids,ridge=.1,max_iter=40)
assert w.shape==initialW.shape and bool(torch.isfinite(w).all())
loop.w_projector.copy_(w);del w,initialW
assert digest(c,True)==nonW
emit({'stage':'sphere_A_fit','support':list(support),'detail':jsafe(detail),'W_sha':data_sha256(loop.w_projector)})
base=eval_all('after_A_fit');acquired={r['case_id']for r in base if r['family']=='A' and r['exact_eos']}
acquired_held=sum(r['case_id']in acquired and r['split']=='heldout'for r in base if r['family']=='A')
if len(acquired)<3 or acquired_held<1:
 emit({'stage':'summary','status':'insufficient_full_vocab_A_acquisition','A_acquired':len(acquired),'heldout':acquired_held});c.close();raise SystemExit(0)
learning(True);anchor=components();trajs={}
with tempfile.TemporaryDirectory(prefix='acquired_swr_') as tmp:
 path=Path(tmp)/'native_anchor.pt';torch.save(c.export_runtime_state(),path)
 for arm in ('read-only','write'):
  c.load_runtime_state(torch.load(path,map_location='cpu',weights_only=True),remove_missing_attributes=True)
  # Rebind owner handles after load (source loads in place).
  loop=c.spiking_language_loop;mesh=c.moe_cortex.synaptic_mesh;assert components()==anchor
  h=c.life.hippo.episodic;w=ZiwagoOrganism.__new__(ZiwagoOrganism);w.core_organism=c;w.evaluation_depth=0
  stats={'episodes_seen':0,'episodes_written':0,'apical_replay_updates':0,'apical_replay_rows':0,'apical_replay_skipped':0,'locators':[],'locator_status_counts':{}}
  writer=w._swr_language_replay_writer(stats);trace=[]
  for i in range(3):
   before=components();report={}
   indices=h.swr_replay(learn=arm=='write',direction='auto',language_replay_write=writer,
       transition_policy='provenance_only',transition_report=report)
   post=components();assert before['clock']==post['clock'] and before['W_sha']==post['W_sha'] and before['ep_bank_sha']==post['ep_bank_sha']
   trace.append(indices)
   emit({'stage':'isolated_native_SWR','arm':arm,'window':i,'indices':indices,'transition_receipt':report,'writer_stats':jsafe(stats),'before':before,'after':post,'whole_organism_ticks':0})
  trajs[arm]=trace
  if arm=='write':assert trace==trajs['read-only']
  if arm=='read-only':assert stats['apical_replay_updates']==0
  mid=eval_all(arm+'_after_SWR');after=train('B',('spiking','hippocampus'),2);emit({'stage':'actual_B_train','arm':arm,**after})
  final=eval_all(arm+'_after_B')
  emit({'stage':'arm_summary','arm':arm,'A_acquired':len(acquired),'A_heldout_acquired':acquired_held,
     'A_retained_after_SWR':sum(r['case_id']in acquired and r['exact_eos']for r in mid),
     'A_retained_after_B':sum(r['case_id']in acquired and r['exact_eos']for r in final),
     'B_exact_after_native_B':sum(r['family']=='B'and r['exact_eos']for r in final)})
emit({'stage':'summary','status':'completed','exact_matched_SWR_indices':trajs['write']==trajs['read-only'],'scope':'isolated actual native hippocampal SWR, not physiological sleep'})
c.close()
