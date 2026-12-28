"""Opt-in selective dendritic post-write projection and TDR support control."""
import functools,sys,math
import torch
from torch.nn import functional as F
import scope_policy as p
from projector_guard import build_basis
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256 as sha
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout as RO
from ziwago.cognition.language.tdr import _pool_a_rank,_pool_b_rank
old_d=[];basis=None;old_vocab=None;old_reference=None;diagnostic_read=None
active_arms=('control','cue-off','tdr-off-after-expansion','budget3','budget3-cue-off')
def setup(ro):
 global basis,old_vocab,old_reference
 assert old_d and basis is None
 basis,s=build_basis(old_d);old_vocab=list(ro.col_to_tok)
 old_reference={name:basis.T@getattr(ro,name)[:,:len(old_vocab)].double() for name in ('w_dend_out','w_core_dend_out')}
 p.log('dend_basis',n=len(old_d),rank=basis.shape[1],sha=sha(basis),singular=s.tolist(),old_vocab=old_vocab,old_reference={k:sha(v) for k,v in old_reference.items()})
def readout_state(ro):
 return {'cols':list(ro.col_to_tok),'poles':len(ro.w_ca3_attractors),'bank':sha(ro.export_state_dict()['bank_router_state']),'dend':sha(ro.w_dend_out[:,:len(ro.col_to_tok)]),'core':sha(ro.w_core_dend_out[:,:len(ro.col_to_tok)]),'traces':sha((ro.w_episode_trace,ro.w_episode_trace_len))}
def select(name):
 assert name in active_arms
 p.arm=name
def install(out):
 r0=p.install(out)
 orig=RO._learn_readout_token;otdr=Flat._language_tdr_context_scores;otrain=Flat.train_wave_with_neuromodulator_reward;od=Flat._language_token_distribution;oc=Flat._language_token_components
 def active(core):return p.arm=='tdr-off-after-expansion' and old_vocab is not None and list(core.dendritic_plateau_readout.col_to_tok)!=old_vocab
 @functools.wraps(od)
 def distribution(self,q,prefix,pos,*args,**kw):
  use=active(self)
  if use:kw['use_tdr']=False
  result=od(self,q,prefix,pos,*args,**kw)
  if use:
   ctx=self._last_mesh_context;assert ctx['tdr_context_candidates']==0 and ctx['tdr_norm']==0.0 and ctx['mesh_decoder_vocabulary']==50257
   p.log('true_tdr_off',case=p.eval_scope,position=int(pos),training=False,zero=True,output_vocab=ctx['mesh_decoder_vocabulary'])
  return result
 @functools.wraps(oc)
 def components(self,q,prefix,pos,*args,**kw):
  use=active(self) and p.scope['wave'] is not None and p.scope['wave']>=4
  if use:
   kw['use_tdr_context']=False;kw['tdr_context_scores']={};kw['candidate_cols']=None
  result=oc(self,q,prefix,pos,*args,**kw)
  if diagnostic_read is not None:
   assert p.scope['wave'] is None
   ctx=self._last_mesh_context;rep=self._last_tdr_report
   assert rep is not None and ctx['mesh_decoder_vocabulary']==50257 and ctx['readout_context_candidates']==len(rep['selected_tokens'])
   assert ctx['tdr_context_candidates']==0 and ctx['tdr_norm']==0.
   p.log('initial_cue_omission',case=p.eval_scope,position=int(pos),selected=list(rep['selected_tokens']),actual_readout_count=ctx['readout_context_candidates'],actual_tdr_norm=ctx['tdr_norm'],actual_vocab=ctx['mesh_decoder_vocabulary'])
  if old_vocab is not None and list(self.dendritic_plateau_readout.col_to_tok)!=old_vocab and p.arm in ('control','cue-off','budget3','budget3-cue-off'):
   ctx=self._last_mesh_context;rep=self._last_tdr_report;assert rep is not None and ctx['mesh_decoder_vocabulary']==50257
   assert ctx['readout_context_candidates']==len(rep['selected_tokens'])
   omit=p.arm in ('cue-off','budget3-cue-off')
   if omit:assert ctx['tdr_context_candidates']==0 and ctx['tdr_norm']==0.0
   p.log('actual_proposal',case=p.eval_scope,position=int(pos),training=p.scope['wave'] is not None,selected=list(rep['selected_tokens']),actual_readout_count=ctx['readout_context_candidates'],actual_tdr_count=ctx['tdr_context_candidates'],actual_tdr_norm=ctx['tdr_norm'],actual_output_vocab=ctx['mesh_decoder_vocabulary'],omitted=omit)
  if use:
   ctx=self._last_mesh_context;assert ctx['tdr_context_candidates']==0 and ctx['tdr_norm']==0.0 and ctx['mesh_decoder_vocabulary']==50257
   p.log('true_tdr_off',case=p.eval_scope,position=int(pos),training=True,zero=True,output_vocab=ctx['mesh_decoder_vocabulary'])
  return result
 Flat._language_token_distribution=distribution;Flat._language_token_components=components
 @functools.wraps(orig)
 def writer(self,d_nmda,q_norm,target_col,f_mod,*args,**kw):
  wave=p.scope['wave']
  if wave is None:return orig(self,d_nmda,q_norm,target_col,f_mod,*args,**kw)
  if wave<=3:
   result=orig(self,d_nmda,q_norm,target_col,f_mod,*args,**kw)
   if result.get('readout_token_updates',0):
    old_d.append(d_nmda.detach().clone().cpu())
   return result
  n=len(self.col_to_tok);names=('w_dend_out','w_core_dend_out')
  before={name:getattr(self,name)[:,:n].detach().clone() for name in names}
  result=orig(self,d_nmda,q_norm,target_col,f_mod,*args,**kw)
  changes={}
  for name in names:
   w=getattr(self,name)[:,:n];delta=w-before[name];Q=basis.to(w.device)
   raw=delta.double();parallel=Q@(Q.T@raw)
   if p.arm in ('projection','both') and bool(delta.count_nonzero()):
    with torch.no_grad():w.copy_((before[name].double()+raw-parallel).to(w))
   actual=w-before[name];changes[name]={'stock_delta':float(raw.norm()),'parallel':float(parallel.norm()),'actual_delta':float(actual.norm()),'actual_parallel':float((Q.T@actual.double()).norm())}
  self._w_eff_cache=None
  p.log('dend_write',target_col=target_col,n_active=n,active_tokens=list(self.col_to_tok),mod=float(f_mod),bank_update=int(result.get('bank_token_updates',0)),native_update=int(result.get('readout_token_updates',0)),changes=changes)
  return result
 @functools.wraps(otdr)
 def tdr(self,query,prefix,memory,**kw):
  expanded=old_vocab is not None and list(self.dendritic_plateau_readout.col_to_tok)!=old_vocab
  restricted=expanded and p.arm in ('budget3','budget3-cue-off')
  old_budget=self.tdr_candidate_budget
  if restricted:self.tdr_candidate_budget=3
  try:stock=otdr(self,query,prefix,memory,**kw)
  finally:
   if restricted:self.tdr_candidate_budget=old_budget
  rep=self._last_tdr_report
  if diagnostic_read is not None:
   assert p.scope['wave'] is None and rep is not None
   return {}
  if expanded and rep is not None and p.arm in ('control','cue-off','budget3','budget3-cue-off'):
   omit=p.arm in ('cue-off','budget3-cue-off')
   p.log('proposal_receipt',case=p.eval_scope,position=len(prefix),active_vocab=len(self.dendritic_plateau_readout.col_to_tok),selected=list(rep['selected_tokens']),budget=rep.get('budget'),mode=rep.get('mode'),actual_native_score_n=len(stock),omitted=omit,score_sha=sha(stock),proposal_role=rep.get('role'))
   # Keep the actual report and the selected-token shortlist intact; only withhold the physical TDR evidence vector.
   if omit:return {}
   return stock
  if old_vocab is None or list(self.dendritic_plateau_readout.col_to_tok)==old_vocab or not stock:return stock
  report=self._last_tdr_report
  if report is None:return stock
  idx=self._tdr_index();n=len(idx.token_ids)
  if report.get('mode')!='full' or n!=len(self.dendritic_plateau_readout.col_to_tok):
   return stock
  bits=idx._query_bits(prefix);a=_pool_a_rank(idx._inverted,bits,n,int(report['pool_a_budget']))
  sims=idx._vsa@F.normalize(query.detach().float(),dim=0).to(idx._vsa.device)
  b=_pool_b_rank(sims,min(int(report['pool_b_budget']),n))
  ca=sorted(((idx.token_to_col[int(token)],float(score))for token,score in memory.items()if int(token) in idx.token_to_col and float(score)>0),key=lambda x:(-x[1],x[0]))[:int(report['pool_c_budget'])]
  c=[i for i,_ in ca]
  from collections import defaultdict
  rs=defaultdict(float);new=defaultdict(float)
  for cols,gain,tag in [(c,1.,'c'),(a,1.,'a'),(b,1.,'b')]:
   for i,col in enumerate(cols):
    t=idx.token_ids[col];v=gain/(i+1.);rs[t]+=v;new[t]+=v*(max(0.,min(1.,float(sims[col]))) if tag=='b' else 1.)
  ok=dict(rs)==stock
  new={k:v for k,v in new.items() if v>0}
  effective=new if ok and new and p.arm in ('support','both') else stock
  if p.eval_scope is not None or p.scope['wave'] is not None:
   p.log('tdr_support',case=p.eval_scope,positions=len(prefix),qualified=ok,applied=effective is not stock,tokens=list(idx.token_ids),cos=sims.tolist(),stock=stock,effective=effective,pool_a=[idx.token_ids[i]for i in a],pool_b=[idx.token_ids[i]for i in b],pool_c=[idx.token_ids[i]for i in c])
  if effective is not stock:
   report['context_scores']=effective
  return effective
 @functools.wraps(otrain)
 def train(self,pairs,wave_idx=1,*args,**kw):
  result=otrain(self,pairs,wave_idx,*args,**kw)
  ro=self.dendritic_plateau_readout
  if wave_idx>=4:
   n=len(ro.col_to_tok);Q=basis.to(ro.w_dend_out.device)
   d={}
   for name in ('w_dend_out','w_core_dend_out'):
    actual=Q.T@getattr(ro,name)[:,:n].double()
    original=torch.zeros_like(actual);original[:,:len(old_vocab)]=old_reference[name]
    delta=actual-original
    d[name]={'old_l2':float(delta[:,:len(old_vocab)].norm()),'new_l2':float(delta[:,len(old_vocab):].norm()),'max_abs':float(delta.abs().max())}
   p.log('dend_endpoint',dose=(wave_idx-3)*120,state=readout_state(ro),drift=d)
  return result
 RO._learn_readout_token=writer;Flat._language_tdr_context_scores=tdr;Flat.train_wave_with_neuromodulator_reward=train
 return lambda:(setattr(Flat,'_language_token_distribution',od),setattr(Flat,'_language_token_components',oc),setattr(RO,'_learn_readout_token',orig),setattr(Flat,'_language_tdr_context_scores',otdr),setattr(Flat,'train_wave_with_neuromodulator_reward',otrain),r0())
