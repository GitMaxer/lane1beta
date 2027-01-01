"""Detached same-receipt native writer dose calibration; no physical event.

The only live writer is called later once with the selected, admitted error.
Shadows are copies of one actual synapse receipt, never live state/clock. Match
the actual marginal fast/slow change relative to a real native baseline writer
on the same copied state, not just error-vector norm.
"""
import copy,random,time,math,hashlib
import numpy as np
import torch
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.local_credit_hooks import ACTIVE
from .local_margin_rule import MAX_ERROR
from .margin_observer import digest

NORM_RTOL=1e-6
NORM_ATOL=1e-8
MAX_SHADOW_CALLS=14
def state_pin(syn):return data_sha256(export_runtime_tree(syn))
def rng_snapshot():return (random.getstate(),np.random.get_state(),torch.random.get_rng_state().clone())
def rng_restore(r):
 random.setstate(r[0]);np.random.set_state(r[1]);torch.random.set_rng_state(r[2])
def rng_pin():
 r=rng_snapshot();n=r[1]
 return hashlib.sha256(repr(r[0]).encode()+repr((n[0],n[2:])).encode()+n[1].tobytes()+r[2].numpy().tobytes()).hexdigest()
def marginal(candidate,base):
 f=(candidate.w_fast-base.w_fast);s=(candidate.w_slow-base.w_slow)
 changed=(f!=0)|(s!=0)
 return dict(norm=float(torch.sqrt(f.double().square().sum()+s.double().square().sum())),sites=int(changed.sum()),rows=int(changed.any(dim=1).sum()),fast_sites=int((f!=0).sum()),slow_sites=int((s!=0).sum()),fast_sha=digest(f),slow_sha=digest(s))
def same_dose(a,b):
 return a['sites']>0 and all(a[k]==b[k]for k in ('sites','rows','fast_sites','slow_sites'))and math.isclose(a['norm'],b['norm'],rel_tol=NORM_RTOL,abs_tol=NORM_ATOL)
def rotations(candidate,eligible):
 # Strong control first: move gradient among all actual silent nonrefractory
 # cells, respecting metabolic/bounds; then same-support magnitude controls.
 for scope,mask in [('silent',eligible),('same_support',candidate>0)]:
  for shift in (17,1,7):
   v=torch.zeros_like(candidate)
   for i in range(len(v)):
    idx=torch.nonzero(mask[i],as_tuple=False).flatten()
    if idx.numel():
     off=shift%int(idx.numel())
     if idx.numel()>1 and not off:off=1
     v[i,idx]=torch.roll(candidate[i,idx],off)
   if not torch.equal(v,candidate):yield scope,shift,v

def calibrate(syn,writer,error,pre,post,args,kw,candidate,eligible):
 t=time.process_time();assert candidate.shape==error.shape==eligible.shape and eligible.dtype==torch.bool
 assert not bool((candidate[~eligible]!=0).any())and float(candidate.abs().max())<=MAX_ERROR+1e-7
 initial=state_pin(syn);rp=rng_pin();rng=rng_snapshot();call_count=0;attempts=[];token=ACTIVE.set(None)
 def shadow(extra):
  nonlocal call_count
  assert call_count<MAX_SHADOW_CALLS
  rng_restore(rng);x=copy.deepcopy(syn);assert state_pin(x)==initial
  # The identical native learning function on a detached synapse object. No
  # organism tick or physical event. Protect all live argument objects.
  call_count+=1
  writer(x,(error+extra).clone()if bool(extra.any())else error.clone(),pre.clone(),post.clone(),*copy.deepcopy(args),**copy.deepcopy(kw))
  return x
 try:
  zero=torch.zeros_like(candidate);base=shadow(zero);base_pin=state_pin(base)
  cand=shadow(candidate);dose=marginal(cand,base)
  accepted=None;selected_sham=zero
  if dose['sites']>0 and dose['norm']>0.:
   for scope,shift,raw in rotations(candidate,eligible):
    if call_count>=MAX_SHADOW_CALLS:break
    scale=1.
    for _ in range(2):
     if call_count>=MAX_SHADOW_CALLS:break
     adj=(raw*scale).clamp(0.,MAX_ERROR)
     if not bool(adj.any())or torch.equal(adj,candidate):break
     trial=shadow(adj);measured=marginal(trial,base)
     matched=same_dose(dose,measured)
     attempts.append(dict(scope=scope,shift=shift,scale=scale,adjunct_norm=float(adj.norm()),marginal=measured,matched=matched))
     if matched:accepted=(trial,measured,scope,shift,scale);selected_sham=adj;break
     if measured['norm']<=0:break
     next_scale=min(MAX_ERROR/max(float(raw.max()),1e-12),max(.05,scale*dose['norm']/measured['norm']))
     if abs(next_scale-scale)<1e-8:break
     scale=next_scale
    if accepted is not None:break
  report=dict(scope='detached same receipt marginal native synapse writer dose',admitted=accepted is not None,shadow_calls=call_count,norm_rtol=NORM_RTOL,norm_atol=NORM_ATOL,candidate_marginal=dose,baseline_pin=base_pin,candidate_pin=state_pin(cand),initial_synapse_pin=initial,attempts=attempts)
  if accepted is None:
   report.update(reason='no_exact_support_count_and_calibrated_norm_match',chosen_marginal=None,sham_pin=None)
   return zero,zero,report
  obj,stats,scope,shift,scale=accepted
  report.update(chosen_marginal=stats,sham_pin=state_pin(obj),sham_scope=scope,shift=shift,scale=scale,candidate_error_norm=float(candidate.norm()),sham_error_norm=float(selected_sham.norm()),marginal_sites_exact=True,marginal_norm_match=True)
  return candidate,selected_sham,report
 finally:
  ACTIVE.reset(token);rng_restore(rng)
  assert state_pin(syn)==initial and rng_pin()==rp
  # The returned report is mutated in finally, before caller receives it.
  if 'report'in locals():report.update(live_synapse_unchanged=True,live_rng_unchanged=True,detached_cpu_seconds=time.process_time()-t)
