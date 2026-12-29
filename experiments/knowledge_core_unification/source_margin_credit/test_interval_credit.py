"""Independent interval and exact CPU rank-one writer component tests."""
import math,unittest
import numpy as np
import torch
from scipy.optimize import minimize
from interval_credit import (direction_set,positive_floors,intervals,violations,project_closest,measure,TOL)
from ziwago.cortex.spiking_language import _update_projector,SpikingLanguageLoop,without_prediction_credit
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'

def f32(x):return np.array(x,dtype=np.float32,order='C')
def f64(x):return np.array(x,dtype=np.float64,order='C')
def i64(x):return np.array(x,dtype=np.int64,order='C')
def margin(S,T):
 return np.array([float(s[t])-max(np.delete(s,t).astype(np.float64))for s,t in zip(S,T)])
def actual_round(W,X,T,x,e,gain,y,f):
 # Original exact native tile arithmetic on disposable W clones; no scope hook.
 V=W.clone();before=data_sha256(W);raw,applied=_update_projector(V,torch.from_numpy(y),torch.from_numpy(e),gain,optimizer='sgd',weight_decay=0.);assert data_sha256(W)==before
 m=margin((torch.from_numpy(X)@V).numpy(),T);return dict(margin=m,violations=int((m-f< -TOL).sum()),raw=raw,applied=applied,W=V)

class Tests(unittest.TestCase):
 def test_exact_two_sided_interval_all_rivals(self):
  X=f32([[1,0]]);S=f32([[.20,.12,.10,.01]]);T=i64([0]);e=f32([0,.6,-.4,-.2]);anchor=f64([.2]);m,f,ok=positive_floors(S,T,anchor);A,l,u,_=intervals(X,S,T,e,.2,f,ok)
  self.assertLess(l[0],0);self.assertEqual(u[0],0.) # nearest positive-slope adverse rival has no slack
  for z in np.linspace(-1,1,101):
   y=f64([z,.3]);s=S.astype(np.float64)+.2*(X@y)*e.astype(np.float64);direct=margin(s,T)>=f-1e-12
   self.assertEqual(bool(direct[0]),violations(A,l,u,y)<=1e-12)
 def test_exact_random_interval_oracle_and_nearest_convex_projection(self):
  rng=np.random.default_rng(4117);checked=0;fallback=0
  for _ in range(24):
   X=f32(rng.normal(size=(5,4)));S=f32(rng.normal(scale=.5,size=(5,7)));T=i64([0,1,2,3,4]);S[np.arange(5),T]=S.max(1)+.04;anchor=f64(margin(S,T)*rng.uniform(.5,2.4,size=5));e=f32(rng.normal(scale=.25,size=7));m,f,ok=positive_floors(S,T,anchor);A,l,u,_=intervals(X,S,T,e,.2,f,ok);x=f64(rng.normal(size=4))
   for _ in range(20):
    z=rng.normal(size=4);direct=margin(S.astype(np.float64)+.2*(X@z)[:,None]*e[None,:],T)>=f-1e-10;self.assertEqual(bool(direct.all()),violations(A,l,u,z)<=1e-10)
   z,rec=project_closest(A,l,u,x);self.assertLessEqual(violations(A,l,u,z),1e-9);self.assertLessEqual(float(np.linalg.norm(z)),float(np.linalg.norm(x))+1e-8)
   if rec['fallback']:fallback+=1;continue
   cons=[]
   for a,lo,up in zip(A,l,u):
    if np.isfinite(lo):cons.append(dict(type='ineq',fun=lambda p,a=a,lo=lo:a@p-lo,jac=lambda p,a=a:a))
    if np.isfinite(up):cons.append(dict(type='ineq',fun=lambda p,a=a,up=up:up-a@p,jac=lambda p,a=a:-a))
   ref=minimize(lambda y:float(np.sum((y-x)**2)),np.zeros_like(x),jac=lambda y:2*(y-x),constraints=cons,method='SLSQP',options={'ftol':1e-12,'maxiter':200})
   self.assertTrue(ref.success,ref.message);self.assertLess(float(np.linalg.norm(z-ref.x)),3e-6);checked+=1
  self.assertGreaterEqual(checked,16);print('independent SLSQP nearest projection checks',checked,'radial fallback',fallback)
 def test_rounded_native_writer_full_vocab_non_eos_rival_and_null_recovery(self):
  self.assertEqual(runtime_source_sha256(),RUNTIME)
  # Rival1 is strongest threatening non-EOS, rival2 is designated EOS control.
  W=torch.tensor([[.20,.10,-.3],[.0,.22,-.24],[.04,.02,-.02]],dtype=torch.float32);X=f32([[1,0,0],[0,1,0]]);S=(torch.from_numpy(X)@W).numpy();T=i64([0,1]);anchor=f64([.2,.44]);x=f32([1,1,1]);e=f32([-.2,.7,-.5]);gain=.2;dirs,rec=direction_set(X,S,T,anchor,x,e,gain,X);f=rec['floors'];results={k:actual_round(W,X,T,x,e,gain,y,f)for k,y in dirs.items()}
  self.assertGreater(results['stock']['violations'],0);self.assertGreater(results['slab_norm_sham']['violations'],0);self.assertEqual(results['slab_null_compensated']['violations'],0);self.assertEqual(results['slab_closest']['violations'],0)
  self.assertGreater(float(x@dirs['slab_null_compensated']),float(x@dirs['radial_margin']));self.assertGreater(float(x@dirs['slab_null_compensated']),float(x@dirs['slab_closest']));print('rounded native tiny margin before/after',margin(S,T),{k:v['margin'].tolist()for k,v in results.items()if k in ('stock','radial_margin','slab_closest','slab_null_compensated','slab_norm_sham')})
 def test_real_native_physical_component_reads_and_rounded_writer(self):
  # Actual 2x32 unclocked MoE/SLL physical event reads; tiny deterministic synthetic nonzero
  # W and labels from current synthetic fixture argmax, not learned semantics.
  def fixture():
   torch.manual_seed(19)
   moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=8,seed=19,collect_telemetry=True)
   for c in moe.columns:
    c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1;c.dendrite.w_syn.zero_();c.dendrite.alpha.zero_();c.w_ff.w_slow.zero_();c.w_ff.w_fast.zero_();c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
    for n in range(4):c.w_ff.w_slow[n*8:(n+1)*8,n]=5.
    c.w_rec.w_slow.zero_();c.w_fb.w_slow.zero_()
   loop=SpikingLanguageLoop(moe,seed=20,learning_rate=.1);tokens=list(range(7));loop.ensure_tokens(tokens);loop.w_projector.copy_(torch.randn(loop.w_projector.shape,generator=torch.Generator().manual_seed(4119))*0.05)
   return moe,loop,tokens
  reads=[];scores=[];ticks=[];base=None;W=None
  for k in (0,1,2,3):
   # Fresh identical deterministic component fixture per physical input.
   # Do not claim exact rollback: the native component export/load path
   # independently failed a whole exported-state digest check.
   moe,loop,tokens=fixture();pin=data_sha256((moe.export_state_dict(),loop.export_state_dict()))
   if base is None:base=pin;W=loop.w_projector.clone();Wsha=data_sha256(W)
   else:self.assertEqual(pin,base)
   out=moe.step(torch.eye(8)[k],learn=False);out.language_onset=True
   self.assertGreater(float(out.combined_spikes.sum()),0.);ticks.extend(f.tick_id for f in out.zone_event_frames)
   with without_prediction_credit(loop):s=loop.predict(out,tokens)
   v=loop.decoder_input(loop.last_features).detach().float().clone();self.assertTrue(loop.last_spike_nonzero);self.assertGreater(float(v.norm()),0.);self.assertTrue(torch.equal(v@W,s));self.assertEqual(data_sha256(loop.w_projector),Wsha);reads.append(v.numpy().copy());scores.append(s.detach().numpy().copy())
  X=f32(reads[:3]);S=f32(scores[:3]);T=i64(S.argmax(1));anchor=f64(margin(S,T)*2.);self.assertTrue((anchor>0).all());x=f32(reads[3]);new=f32(scores[3]);new_target=(int(new.argmax())+1)%7;e=-torch.softmax(torch.from_numpy(new),0);e[new_target]+=1;error=e.numpy().copy();dirs,rec=direction_set(X,S,T,anchor,x,error,.1,X)
  checked={k:actual_round(W,X,T,x,error,.1,y,rec['floors'])for k,y in dirs.items()};self.assertEqual(checked['slab_null_compensated']['violations'],0);self.assertEqual(checked['slab_closest']['violations'],0);self.assertEqual(data_sha256(loop.w_projector),Wsha);self.assertEqual(ticks,[1]*4)
  print('four fresh state-matched real MoE reads; actual W clone rounded comparison', {k:(v['violations'],v['applied'])for k,v in checked.items()if k in ('stock','radial_margin','uniform_slack_compensated','slab_null_compensated','slab_norm_sham')})
 def test_detached_native_stage_exact_current_scores_and_state_neutral_rejection(self):
  from native_stage import stage_native,score
  W=torch.tensor([[.20,.10,-.3],[.0,.22,-.24],[.04,.02,-.02]],dtype=torch.float32);X=f32([[1,0,0],[0,1,0]]);S=score(W,X);T=i64([0,1]);a=f64([.2,.44]);x=f32([1,1,1]);e=f32([-.2,.7,-.5]);before=data_sha256(W)
  staged,record=stage_native(W,X,S,T,a,x,e,.2,X);self.assertIsNotNone(staged);self.assertEqual(record['status'],'DETACHED_ROUNDED_REFERENCE_ONLY');self.assertFalse(record['execution_permitted']);self.assertFalse(record['source_authority']);self.assertEqual(data_sha256(W),before);self.assertNotEqual(data_sha256(staged),before)
  bad=S.copy();bad[0,0]+=.01
  with self.assertRaisesRegex(ValueError,'stale'):
   stage_native(W,X,bad,T,a,x,e,.2,X)
  self.assertEqual(data_sha256(W),before)
  badW=W.clone();badW[0,0]=33.
  with self.assertRaisesRegex(ValueError,'bounded'):
   stage_native(badW,X,S,T,a,x,e,.2,X)
  self.assertEqual(data_sha256(W),before)
 def test_nonpositive_rows_unprotected_fail_closed_and_input_immutable(self):
  X=f32([[1,0],[0,1]]);S=f32([[.1,.2,.3],[.4,.4,.1]]);T=i64([0,0]);anchor=f64([.4,.5]);x=f32([1,1]);e=f32([.5,-.4,-.1]);dirs,rec=direction_set(X,S,T,anchor,x,e,.1,X);self.assertEqual(rec['current_positive'],0);self.assertTrue(np.array_equal(dirs['slab_null_compensated'],x))
  for bad in (f32([np.nan,1]),f32([0,0]),f32([1,1,1])):
   with self.assertRaises(ValueError):direction_set(X,S,T,anchor,bad,e,.1,X)
  for badgain in (0,float('nan'),1.):
   with self.assertRaises(ValueError):direction_set(X,S,T,anchor,x,e,badgain,X)
  with self.assertRaises(ValueError):direction_set(X,S,i64([0,3]),anchor,x,e,.1,X)
  with self.assertRaises(ValueError):direction_set(X,S,T,anchor,x,e,.1,f32([[np.inf,0]]))
  self.assertTrue(np.array_equal(x,f32([1,1])));self.assertTrue(np.array_equal(S,f32([[.1,.2,.3],[.4,.4,.1]])))
if __name__=='__main__':unittest.main(verbosity=2)
