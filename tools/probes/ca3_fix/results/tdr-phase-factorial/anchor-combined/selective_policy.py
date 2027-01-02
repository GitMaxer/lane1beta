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
from ziwago.cortex.next16_core import CorticalColumnarSubBankRouter as BR
old_d=[];basis=None;old_vocab=None;old_reference=None
active_arms=('control','bank-separate','bank+projection')
old_bank_hashes={};old_domains=set();route_mode='stock';active_core=None;route_conflict=None
def setup(ro):
 global basis,old_vocab,old_reference
 assert old_d and basis is None
 basis,s=build_basis(old_d);old_vocab=list(ro.col_to_tok)
 old_bank_hashes.update({i:sha(ro.bank_router.banks[i]) for i in {d['bank'] for d in ro.bank_router.domains.values()}});old_domains.update(ro.bank_router.domains)
 p.log('bank_basis',old_banks=old_bank_hashes,old_domains=sorted(old_domains))
 old_reference={name:basis.T@getattr(ro,name)[:,:len(old_vocab)].double() for name in ('w_dend_out','w_core_dend_out')}
 p.log('dend_basis',n=len(old_d),rank=basis.shape[1],sha=sha(basis),singular=s.tolist(),old_vocab=old_vocab,old_reference={k:sha(v) for k,v in old_reference.items()})
def readout_state(ro):
 return {'cols':list(ro.col_to_tok),'poles':len(ro.w_ca3_attractors),'bank':sha(ro.export_state_dict()['bank_router_state']),'dend':sha(ro.w_dend_out[:,:len(ro.col_to_tok)]),'core':sha(ro.w_core_dend_out[:,:len(ro.col_to_tok)]),'traces':sha((ro.w_episode_trace,ro.w_episode_trace_len))}
def select(name):
 assert name in active_arms
 p.arm=name
def install(out):
 r0=p.install(out)
 orig=RO._learn_readout_token;otdr=Flat._language_tdr_context_scores;otrain=Flat.train_wave_with_neuromodulator_reward;ob=BR.learn_sparse;op=BR.predict_sparse;oc=Flat._language_token_components;osc=Flat._language_score_context
 @functools.wraps(oc)
 def components(self,*args,**kw):
  global active_core,route_conflict
  assert active_core is None
  active_core=self;route_conflict=None
  try:
   result=oc(self,*args,**kw)
   if route_mode!='stock':
    ctx=self._last_mesh_context
    assert ctx['mesh_decoder_vocabulary']==50257 and ctx['readout_context_candidates']==len(self._last_tdr_report['selected_tokens'])
    if route_mode in ('conflict-cue-off','anchor-conflict-cue-off') and route_conflict:assert ctx['tdr_norm']==0.
    p.log('route_cue_actual',mode=route_mode,case=p.eval_scope,conflict=route_conflict,tdr_norm=ctx['tdr_norm'],actual_candidates=ctx['readout_context_candidates'],actual_vocab=ctx['mesh_decoder_vocabulary'])
   return result
  finally:active_core=None;route_conflict=None
 Flat._language_token_components=components
 @functools.wraps(op)
 def bank_read(self,pole_vec64,features,token_ids):
  scores=op(self,pole_vec64,features,token_ids)
  if p.eval_scope is not None:
   key,q=self._pole(pole_vec64);route=self.route_pole_to_sub_bank(pole_vec64);nearest=None;sim=None
   if self.domains:
    nearest=max(self.domains,key=lambda k:float(torch.dot(q,self.domains[k]['pole'])))
    sim=float(torch.dot(q,self.domains[nearest]['pole']))
   rec=torch.tensor(self._scores(self.banks[route],self._features(features),self._tokens(token_ids)),device=features.device,dtype=features.dtype)
   p.log('bank_read',case=p.eval_scope,key=key,exact_key=key in self.domains,tracked_old_domain=key in old_domains,nearest=nearest,nearest_similarity=sim,route=route,route_old_bank=route in old_bank_hashes,route_bank_sha=sha(self.banks[route]),actual_scores_sha=sha(scores),qualified=torch.equal(rec,scores),n_domains=len(self.domains))
  if route_mode in ('anchor','conflict-cue-off','anchor-conflict-cue-off'):
   global route_conflict
   assert p.scope['wave'] is None and active_core is not None
   key,q=self._pole(pole_vec64);route=self.route_pole_to_sub_bank(pole_vec64);core=active_core
   ids=list(core.last_selected_ca3_pole_indices);res=list(core.last_selected_ca3_pole_resonances);ro=core.dendritic_plateau_readout
   eligible=False;index=None;anchor_key=None;anchored_bank=None;reason='no_unique_native_selected_pole';actual=scores
   if len(ids)==1 and 0<=int(ids[0])<len(ro.w_ca3_attractors):
    index=int(ids[0]);anchor_key,_=self._pole(ro.w_ca3_attractors[index])
    if anchor_key in self.domains:
     anchored_bank=self.domains[anchor_key]['bank'];eligible=True;reason='observed_exact_pole_domain'
     if route_mode in ('anchor','anchor-conflict-cue-off'):
      actual=torch.tensor(self._scores(self.banks[anchored_bank],self._features(features),self._tokens(token_ids)),device=features.device,dtype=features.dtype)
    else:reason='native_pole_has_no_exact_bank_domain'
   route_conflict=bool(eligible and anchored_bank!=route)
   p.log('bank_anchor',mode=route_mode,conflict=route_conflict,case=p.eval_scope,position=None,exact_query_key=key in self.domains,selected_ids=ids,selected_resonance=res,anchor_key=anchor_key,pole=index,eligible=eligible,reason=reason,stock_route=route,anchor_route=anchored_bank,stock_sha=sha(scores),actual_sha=sha(actual),stock_delta=float((actual-scores).norm()),active_tokens=list(token_ids))
   return actual
  return scores
 BR.predict_sparse=bank_read
 @functools.wraps(osc)
 def score_context(self,token_ids,scores,q_vec,*args,**kw):
  vector=osc(self,token_ids,scores,q_vec,*args,**kw)
  caller=sys._getframe(1)
  if route_mode in ('anchor','conflict-cue-off','anchor-conflict-cue-off') and caller.f_code.co_name=='_language_token_components' and scores is caller.f_locals.get('tdr_context_scores'):
   assert p.scope['wave'] is None and active_core is self and route_conflict is not None
   reduced=route_mode in ('conflict-cue-off','anchor-conflict-cue-off') and route_conflict
   actual=torch.zeros_like(vector) if reduced else vector
   rep=self._last_tdr_report
   p.log('route_cue',mode=route_mode,case=p.eval_scope,position=int(caller.f_locals['pos']),conflict=route_conflict,omitted=reduced,selected=list(rep['selected_tokens']),score_sha=sha(scores),before_norm=float(vector.norm()),actual_norm=float(actual.norm()),before_sha=sha(vector),actual_sha=sha(actual))
   return actual
  return vector
 Flat._language_score_context=score_context
 @functools.wraps(ob)
 def bank_write(self,pole_vec64,*args,**kw):
  if p.scope['wave'] is None or p.scope['wave']<=3:return ob(self,pole_vec64,*args,**kw)
  key,_=self._pole(pole_vec64);native=self.route_pole_to_sub_bank(pole_vec64);old={i:sha(self.banks[i]) for i in old_bank_hashes};occupied={d['bank'] for d in self.domains.values()};free=next((i for i in range(self.n_banks) if i not in occupied),None)
  separate=p.arm in ('bank-separate','bank+projection') and key not in self.domains and native in old_bank_hashes and free is not None
  prev=self.route_pole_to_sub_bank
  if separate:
   def route(q):
    k,_=self._pole(q);return free if k==key else prev(q)
   self.route_pole_to_sub_bank=route
  try:result=ob(self,pole_vec64,*args,**kw)
  finally:
   if separate:del self.route_pole_to_sub_bank
  new={i:sha(self.banks[i]) for i in old_bank_hashes}
  p.log('bank_write',key=key,known_old=key in old_domains,native_bank=native,free=free,separate=separate,accepted=bool(result['accepted']),committed_bank=result['bank'],new_domain=key in self.domains,old_bank_unchanged=old==new,old_bank_persistent=old_bank_hashes==new,all_domains=len(self.domains),used=self.memory_usage_bytes,reason=result.get('reason'))
  return result
 BR.learn_sparse=bank_write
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
   if p.arm in ('bank+projection',) and bool(delta.count_nonzero()):
    with torch.no_grad():w.copy_((before[name].double()+raw-parallel).to(w))
   actual=w-before[name];changes[name]={'stock_delta':float(raw.norm()),'parallel':float(parallel.norm()),'actual_delta':float(actual.norm()),'actual_parallel':float((Q.T@actual.double()).norm())}
  self._w_eff_cache=None
  p.log('dend_write',target_col=target_col,n_active=n,active_tokens=list(self.col_to_tok),mod=float(f_mod),bank_update=int(result.get('bank_token_updates',0)),native_update=int(result.get('readout_token_updates',0)),changes=changes)
  return result
 @functools.wraps(otdr)
 def tdr(self,query,prefix,memory,**kw):
  stock=otdr(self,query,prefix,memory,**kw)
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
 return lambda:(setattr(Flat,'_language_token_components',oc),setattr(Flat,'_language_score_context',osc),setattr(BR,'predict_sparse',op),setattr(BR,'learn_sparse',ob),setattr(RO,'_learn_readout_token',orig),setattr(Flat,'_language_tdr_context_scores',otdr),setattr(Flat,'train_wave_with_neuromodulator_reward',otrain),r0())
