"""Prospective native per-column RMS direction with stock rank-one update energy.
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
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import panel,capture,free,training_arrays,sphere_competitor_fit,check_vocab
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--optimizer',choices=('rms-scaled',),required=True);a=p.parse_args()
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
loop.projector_optimizer='rmsprop'
cols={str(t):ids.index(t) for t in [*color_ids.values(),c.eos_token_id]};tracked=list(cols.values());cls=type(loop);original=cls.learn;changes=[]
def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
 assert owner is loop
 prior=owner.w_projector[:,tracked].detach().clone();before_rms=getattr(owner,'_projector_rms_state',None);before_hash=data_sha256(before_rms) if before_rms is not None else None
 rv=original(owner,out,target_token,token_ids,task_modulation,modulators)
 q=owner.w_projector[:,tracked].detach();rms=getattr(owner,'_projector_rms_state',None);named={}
 for i,k in enumerate(cols):
  named[k]={'old_norm':float(prior[:,i].norm()),'new_norm':float(q[:,i].norm()),'delta_norm':float((q[:,i]-prior[:,i]).norm()),'cosine':float(torch.nn.functional.cosine_similarity(prior[:,i],q[:,i],dim=0)), 'rms_state':float(rms[cols[k]]) if rms is not None else None}
 row={'stage':'actual_update_geometry','target':int(target_token),'tick_ids':[f.tick_id for f in out.zone_event_frames],'reported_update':bool(rv.get('updated')),'columns':named,'rms_pre_sha':before_hash,'rms_post_sha':data_sha256(rms) if rms is not None else None,'rms_max':float(rms.max()) if rms is not None else None,'task_modulation':float(task_modulation)}
 changes.append(row);emit(row);return rv
original_update=sl._update_projector;gain_receipts=[]
def scaled_rms(weights,features,error,gain,**kwargs):
 assert kwargs.get('optimizer')=='rmsprop' and kwargs.get('weight_decay',0.)==0.
 # Predict the SAME native EMA update in a detached tensor; original native
 # updater owns the actual state mutation. Global rescale matches unrounded
 # rank-one SGD proposed L2 on this actual x/error/gain; no target/EOS weighting.
 x,e=features.to(weights),error.to(weights);r=kwargs['rms_state'];decay=kwargs['rms_decay'];eps=kwargs['rms_eps']
 new=r.clone();new.mul_(decay).add_((x.square().sum()/max(1,x.numel())*e.square()).to(new),alpha=1-decay)
 eff=e/(new.to(e).sqrt()+eps);scale=float(e.norm()/eff.norm().clamp_min(1e-30));assert 0<scale and np.isfinite(scale)
 baseline=float(float(gain)*x.norm()*e.norm());row={'stage':'actual_rms_gain_match','index':len(gain_receipts),'baseline_native_sgd_intended_l2':baseline,'unscaled_native_rms_intended_l2':float(float(gain)*x.norm()*eff.norm()),'gain_scale':scale,'native_gain':float(gain)}
 raw,applied=original_update(weights,features,error,gain*scale,**kwargs)
 actual=kwargs['rms_state'];row.update(actual_proposed_l2=raw,actual_applied_l2=applied,ema_expected_exact=bool(torch.equal(actual,new)),relative_proposed_error=abs(raw-baseline)/max(baseline,1e-30))
 # Track blockwise FP32 reduction independently of analytic outer-product L2.
 # Initial run aborted before emitting this residual; preserve it this time.
 gain_receipts.append(row);emit(row);assert row['ema_expected_exact'];assert row['relative_proposed_error']<1e-3;return raw,applied
try:
 cls.learn=learn;sl._update_projector=scaled_rms
 result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus'))
finally:cls.learn=original;sl._update_projector=original_update
rms=getattr(loop,'_projector_rms_state',None);rms_after=data_sha256(rms) if rms is not None else None
emit({'stage':'optimizer_receipt','method':a.optimizer,'learning_rate':loop.learning_rate,'rms_decay':loop.projector_rms_decay,'rms_eps':loop.projector_rms_eps,'rms_after_sha':rms_after,'actual_updates':len(changes)})
post=components();check_vocab(c,ids)
keys=('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs','spiking_readout_update_norm_sum','spiking_readout_applied_delta_norm_sum','spiking_mesh_vector_encoder_applied_delta_norm_sum','spiking_temporal_encoder_applied_delta_norm_sum','synaptic_mesh_update_norm_sum','hippocampal_episodes_trained','pair_training_status_counts','pair_training_statuses')
emit({'stage':'native_B_train','before':pre,'after':post,'training_receipt':{k:jsafe(result.get(k)) for k in keys},'physical_ticks':post['clock']-pre['clock']})
native=evaluate('after_native_B',('A','B'))
assert (data_sha256(loop._projector_rms_state) if loop._projector_rms_state is not None else None)==rms_after
emit({'stage':'summary','status':'completed','optimizer':a.optimizer,'A_acquired':len(acquired),'heldout':acquired_held,'A_retained_native_B':sum(r['case_id'] in acquired and r['exact_eos'] for r in native),'B_exact_after_native_B':sum(r['family']=='B' and r['exact_eos'] for r in native),'post_native_owner_exact':components()==post,'post_eval_optimizer_exact':True})
c.close()
