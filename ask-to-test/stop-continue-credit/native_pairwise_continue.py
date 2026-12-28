"""Prospective native W-only pairwise raw target/EOS margin shaping at matched instantaneous energy.
Use published exact physical capture and source-sphere CE on existing W only,
then a real spiking+hippocampus native training wave at full vocabulary.
No source changes or private checkpoint."""
import argparse,collections,dataclasses,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.cortex import spiking_language as sl
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import panel,capture,free,training_arrays,sphere_competitor_fit,check_vocab
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--optimizer',choices=('pairwise-energy',),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c,omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
def jsafe(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist() if x.numel()<=256 else {'shape':list(x.shape),'sha':data_sha256(x)}
 if isinstance(x,dict):return {str(k):jsafe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [jsafe(v) for v in x]
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x if x is None or isinstance(x,(int,float,str,bool)) else repr(type(x))
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
cases,color_ids=panel(c,size='tiny');cases=[r for r in cases if r.family in ('A','B')];loop=c.spiking_language_loop;mesh=c.moe_cortex.synaptic_mesh
ids=tuple(range(50257));assert set(c._id_to_token_raw)==set(ids);loop.ensure_tokens(ids);check_vocab(c,ids)
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
def components():
 return {'W_sha':data_sha256(loop.w_projector),'E_sha':data_sha256(loop.mesh_vector_encoder),'T_sha':data_sha256(loop.temporal_encoder),'mesh_sha':data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights)),'core_weights_sha':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask) for k in ('w_ff','w_rec','w_fb')] for col in c.moe_cortex.columns]),'nonW_sha':digest(c,True),'full_sha':digest(c),'clock':int(c.chemistry.tick),'vocab_count':len(loop.token_ids)}
nonW=digest(c,True);initialW=loop.w_projector.detach().clone()
emit({'stage':'start','source_sha':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'optimizer':a.optimizer,'seed':a.seed,'shape':[4,256],'torch':torch.__version__,'actual_vocab':len(ids),'cases':[dataclasses.asdict(r) for r in cases],'initial':components(),'recovery_eval':1,'training_recovery':0})
with ExternalEvaluationBackupCache() as cache:
 captures=[capture(c,r,ids,cache,recovery=1,release=True) for r in cases if r.family=='A' and r.split=='train']
assert digest(c,True)==nonW
emit({'stage':'capture_A','rows':[r[2] for r in captures],'events':sum(len(r[1]) for r in captures),'expected':8,'exact_restore':True})
x,y=training_arrays(captures)
w,support,detail=sphere_competitor_fit(initialW,x,y,ids,ridge=.1,max_iter=40)
assert w.shape==initialW.shape and bool(torch.isfinite(w).all())
loop.w_projector.copy_(w);del w
assert digest(c,True)==nonW;A_W=loop.w_projector.detach().clone()
emit({'stage':'sphere_A_fit','support':list(support),'detail':jsafe(detail),'W_sha':data_sha256(A_W)})
def evaluate(stage,fams):
 before=components();rr=[]
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   if case.family in fams:rr.append(free(c,case,ids,cache,recovery=1,release=True,max_tokens=3))
 assert components()==before
 emit({'stage':stage,'rows':rr,'exact_restore':True,'components':before});return rr
before=evaluate('after_A',('A','B'));acquired={r['case_id'] for r in before if r['family']=='A' and r['exact_eos']}
acquired_held=sum(r['case_id'] in acquired and r['split']=='heldout' for r in before if r['family']=='A')
if len(acquired)<3 or acquired_held<1:
 emit({'stage':'summary','status':'insufficient_full_vocab_A_acquisition','A_acquired':len(acquired),'heldout':acquired_held});c.close();raise SystemExit(0)
del initialW
c.learning_enabled=True;c.life.learning_enabled=True;loop.learning_enabled=True
pre=components()
pairs=[TokenizedDialogPair(source_dataset='ask_to_test_original_lexical',stimulus_ids=c.encode_text(r.prompt),response_ids=[r.target],quality_reward_hint=1.0,split='train') for r in cases if r.family=='B' and r.split=='train']
# This is the existing source option, not an external optimizer or modified update.
assert getattr(loop,'_projector_rms_state',None) is None
loop.projector_optimizer='rmsprop' if a.optimizer=='rmsprop' else 'sgd'
# Adequacy threshold: minimum strictly positive native train-A EOS winner
# margin among already acquired train-A completed sequences. No heldout is
# used; if no train-A EOS margin attestation exists, refuse the gate arm.
train_stop_margins=[]
for r in before:
 if r['family']=='A' and r['split']=='train' and r['exact_eos']:
  m=r['full_rank'][1]['top2_margin'];assert m is not None and m>=0.;train_stop_margins.append(float(m))
positive=[m for m in train_stop_margins if m>0.]
if a.optimizer=='stop-gate' and not positive:raise ValueError('no train-A positive STOP margin for gate')
threshold=min(positive) if positive else None
emit({'stage':'train_only_adequacy','train_A_correct_stop_margins':train_stop_margins,'threshold':threshold,'heldout_used':False,'law':a.optimizer})
cls=type(loop);original=cls.learn;original_update=sl._update_projector;pending={};rows=[];eos=int(c.eos_token_id);eoscol=loop.token_to_col[eos]
def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
 assert owner is loop and not pending
 receipt=_PREDICTIONS.get(owner)
 if receipt is not None and receipt[0] is out:
  scores=receipt[2].detach();assert scores.numel()==50257 and torch.isfinite(scores).all();tcol=owner.token_to_col[int(target_token)]
  # Native receipt is observed before native learning consumes it.
  wtop=torch.topk(scores,2);winner=int(wtop.indices[0]);eos_score=float(scores[eoscol]);target_score=float(scores[tcol]);other=float(wtop.values[1 if winner==eoscol else 0]);nll=float(torch.logsumexp(scores.detach().double(),dim=0)-scores[tcol].double());p_eos=float(np.exp(eos_score-target_score-nll));p_act=float(torch.softmax(scores,dim=0)[eoscol]);
  pending.update(target=int(target_token),stop=int(target_token)==eos,ticks=[f.tick_id for f in out.zone_event_frames],raw_score_eos=eos_score,raw_score_target=target_score,eos_margin=eos_score-other,eos_winner=winner==eoscol,raw_winner=owner.token_ids[winner],target_nll_fp64=nll,eos_prob_fp64=p_eos,eos_prob_native=p_act,raw_score_sha=data_sha256(scores),native_task_modulation=float(task_modulation),feature_sha=data_sha256(owner.decoder_input(owner.last_features)))
  # FP64 logsumexp vs native FP32 softmax can differ at large RMS logits;
  # record the measured discrepancy before any diagnostic refusal.
  pending['formula_abs_error']=abs(p_eos-p_act);pending['formula_relative_error']=abs(p_eos-p_act)/max(p_eos,1e-300)
  if abs(p_eos-p_act)>=max(1e-10,p_eos*2e-6):emit({'stage':'probability_precision_observation','target':int(target_token),'tick_ids':pending['ticks'],'p_fp64':p_eos,'p_native_fp32':p_act,'abs_error':pending['formula_abs_error'],'relative_error':pending['formula_relative_error']})
  assert abs(p_eos-p_act)<max(1e-8,p_eos*1e-4)
 try:return original(owner,out,target_token,token_ids,task_modulation,modulators)
 finally:pending.clear()
def update(weights,features,error,gain,**kwargs):
 assert pending and weights is loop.w_projector;assert error.numel()==50257
 x=features.detach().float();err=error.detach().float();e=float(err[eoscol]);assert abs(e-((1. if pending['stop'] else 0.)-pending['eos_prob_native']))<1e-7
 expected_effective=e
 if kwargs.get('optimizer')=='rmsprop':
  rs=kwargs['rms_state'];future=rs.clone();future.mul_(kwargs['rms_decay']).add_((x.square().sum()/max(1,x.numel())*err.square()).to(future),alpha=1.-kwargs['rms_decay']);expected_effective=float(err[eoscol]/(future[eoscol].sqrt()+kwargs['rms_eps']))
 v=x*float(gain)*e;veff=x*float(gain)*expected_effective
 should_gate=(a.optimizer=='w-frozen' or (a.optimizer=='stop-gate' and pending['stop'] and pending['eos_margin']>=threshold))
 # All candidates remain present. Add a pairwise logistic loss only on real
 # CONTINUE training targets; no label or target enters inference. Fixed
 # margin=0, weight=1 predeclared, globally rescale to stock same-input CE L2.
 shaped=error;pairwise=0.;scale=1.
 if not pending['stop']:
  pairwise=float(torch.sigmoid(torch.tensor(pending['raw_score_eos']-pending['raw_score_target'],dtype=torch.float64)));shaped=error.clone();shaped[eoscol]-=pairwise;shaped[loop.token_to_col[pending['target']]]+=pairwise
  scale=float(error.norm()/shaped.norm().clamp_min(1e-30));shaped.mul_(scale)
 effective_e=float(shaped[eoscol]);veff=x*float(gain)*effective_e
 old=weights[:,eoscol].detach().clone();before_sha=data_sha256(weights) if should_gate else None
 if should_gate:raw=applied=0.;assert data_sha256(weights)==before_sha
 else:raw,applied=original_update(weights,features,shaped,gain,**kwargs)
 actual=weights[:,eoscol].detach()-old
 row={'stage':'actual_stop_continue_credit',**pending,'eos_signed_ce_error':e,'gain':float(gain),'x_norm':float(x.norm()),'scalar_CE_eos_vector':v.cpu().tolist(),'optimizer_effective_eos_vector':veff.cpu().tolist(),'actual_eos_delta':actual.cpu().tolist(),'x_sha':data_sha256(x),'ce_vector_norm':float(v.norm()),'effective_vector_norm':float(veff.norm()),'actual_eos_delta_norm':float(actual.norm()),'actual_readout_applied_norm':applied,'source_proposed_norm':raw,'W_gate':should_gate,'optimizer':a.optimizer,'pairwise_logistic_error':pairwise,'energy_scale':scale,'shaped_eos_error':effective_e,'stock_error_l2':float(error.norm()),'shaped_error_l2':float(shaped.norm()),'eos_norm_before':float(old.norm()),'eos_norm_after':float(weights[:,eoscol].norm())}
 rows.append(row);emit(row);return raw,applied
try:
 cls.learn=learn;sl._update_projector=update
 result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus'))
finally:cls.learn=original;sl._update_projector=original_update
rms=getattr(loop,'_projector_rms_state',None);rms_after=data_sha256(rms) if rms is not None else None
emit({'stage':'credit_receipt','method':a.optimizer,'learning_rate':loop.learning_rate,'stop_gated':sum(r['W_gate'] and r['stop'] for r in rows),'all_gated':sum(r['W_gate']for r in rows),'actual_scored_updates':len(rows),'rms_after_sha':rms_after})
if a.optimizer=='w-frozen':assert data_sha256(loop.w_projector)==data_sha256(A_W)
post=components();check_vocab(c,ids)
keys=('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','spiking_mesh_vector_encoder_applied_delta_norm_sum','spiking_temporal_encoder_applied_delta_norm_sum','synaptic_mesh_update_norm_sum','hippocampal_episodes_trained','pair_training_status_counts','pair_training_statuses')
emit({'stage':'native_B_train','before':pre,'after':post,'training_receipt':{k:jsafe(result.get(k)) for k in keys},'physical_ticks':post['clock']-pre['clock']})
native=evaluate('after_native_B',('A','B'))
assert (data_sha256(loop._projector_rms_state) if loop._projector_rms_state is not None else None)==rms_after
emit({'stage':'summary','status':'completed','optimizer':a.optimizer,'A_acquired':len(acquired),'heldout':acquired_held,'A_retained_native_B':sum(r['case_id'] in acquired and r['exact_eos'] for r in native),'B_exact_after_native_B':sum(r['family']=='B' and r['exact_eos'] for r in native),'post_native_owner_exact':components()==post,'post_eval_optimizer_exact':True})
c.close()
