#!/usr/bin/env python3
"""Independent detached V23 owner-binding fixture using exact donor Gate ctor.
Fake Flat state/digest/BPE, no native owner allocated or trained. No root edits.
"""
from __future__ import annotations
import argparse,asyncio,contextlib,copy,hashlib,importlib.util,json,random,sys,threading,types
import numpy as np
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;ENG=HERE.parent.parent/'blue_hmce_engineering';sys.path.insert(0,str(ENG))
import native_hmce_core_v23 as v

class FakeFlat:
 def __init__(self):
  self.payload=0;self.chemistry=types.SimpleNamespace(tick=0);self.spiking_language_loop=types.SimpleNamespace(w_projector=torch.zeros(2,2));self.dendritic_plateau_readout=types.SimpleNamespace(w_ca3_attractors=torch.empty(0,64),clean_up_stimulus_in_ca3_attractor=lambda *a,**kw:None,register_episode_trace=lambda *a,**kw:None);self.ca3_contrast_memory=None

 @contextlib.contextmanager
 def evaluation_context(self,**kw):
  p,t,w=self.payload,self.chemistry.tick,self.spiking_language_loop.w_projector.clone()
  try:yield self
  finally:self.payload=p;self.chemistry.tick=t;self.spiking_language_loop.w_projector.copy_(w)

def fake_digest(c):return hashlib.sha256(f'{c.payload}:{c.chemistry.tick}'.encode()).hexdigest()
def data_sha(x):return hashlib.sha256(x.numpy().tobytes()).hexdigest()

def runtime(module):
 # Actual exact donor files loaded private; only runtime object and actual
 # BPE/digest witness callbacks are fake owner-free fixture substitutes.
 rt=object.__new__(module.PinnedNative);rt._kernel_lease=None;rt._closed=False;rt.g11=module.load_private('run_g11.py');rt.source=module.load_private('source_hidden.py');rt.source.install(rt.g11);rt.Flat=FakeFlat;rt.torch=torch;rt.nr=types.SimpleNamespace(digest=fake_digest,data_sha256=data_sha,ExternalEvaluationBackupCache=contextlib.nullcontext);rt.runtime_sha='fixture'
 def fake_bpe(core,s):
  # Source roster still parsed by actual exact source_hidden; IDs only fake.
  return list(s.raw),dict(key=list(rt.source.source_key(s)),raw_sha=s.digest)
 rt.source.source_bpe=fake_bpe;rt.g11.source_bpe=fake_bpe;return rt

def roster(rt):
 S=rt.g11.Source;refs=('Alice','James','Sophie','Daniel');out=[]
 for i in (0,2):
  for a,b in [(refs[i],refs[i+1]),(refs[i+1],refs[i])]:
   for role in ('sender','recipient'):
    raw=f'Dawn file: {a} sent a parcel to {b}. Give the {role} badge.'.encode();out.append(S('k'+str(len(out)),0,raw,'train','B',0))
 return tuple(out)

def load_reviewed():
 spec=importlib.util.spec_from_file_location('v23_reviewed',HERE/'reviewed_v23.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.DONOR=v.DONOR;return m

def attempt(f):
 try:r=f();return dict(accepted=True,value=r)
 except (RuntimeError,ValueError,TypeError,AttributeError)as e:return dict(accepted=False,error=str(e))

def exercise_scope(module):
 rt=runtime(module);s=roster(rt);S=rt.g11.Source;neg=S('negative',0,b'Dawn file: Helen sent a parcel to Alice. Give the sender badge.','negative','N',0);s=s+(neg,);owner=FakeFlat();sink=[];p=module.Policy(enabled=True);old=rt.g11.source_scope
 # Actual donor Gate.scope and Gate.source_event run; stand-in native
 # source_scope and evaluation body supply controlled source receipt only.
 @contextlib.contextmanager
 def source_scope(core,gate,sources,mode,emit,training):
  table={x.source_id:x for x in sources}
  def occurrence(key):
   z=table[key];begin=dict(stage='hmce_begin',source=key,raw_sha=z.digest,split=z.split,train=training,prompt_ids=list(z.raw));gate.source_event(begin);emit(begin);gate.source_event(dict(stage='hmce_selected',source=key))
  core.fixture_occurrence=occurrence
  try:yield
  finally:del core.fixture_occurrence
 rt.g11.source_scope=source_scope;k=module.Kernel(rt,owner,s,p,emit=sink.append);res={}
 try:
  before=k.state();key=s[0].source_id
  with k.read(key)as actual:
   assert actual is owner;actual.fixture_occurrence(key);actual.payload=2;actual.chemistry.tick=6;actual.spiking_language_loop.w_projector.add_(1)
  res['actual_gate_read_restored']=k.state()['stamp']==before['stamp'];res['receipt_chain_count']=len(sink);res['runtime_close_while_leased']=attempt(rt.close)
  def held_train():
   with k.train(['negative']):pass
  res['negative_train_preflight']=attempt(held_train);res['still_usable_after_preflight_refusal']=attempt(k.state)['accepted']
  # Actual Gate scope entered: no native writer or teacher; deliberately
  # raise after exact source to verify scope failure quarantine + teardown.
  def failed_training():
   with k.train([key])as actual:
    actual.fixture_occurrence(key);actual.payload=3;raise RuntimeError('simulated training fault')
  res['training_error']=attempt(failed_training);res['poisoned_state_refusal']=attempt(k.state);res['gate_idle_after_fault']=k.gate.thread is None and k.gate.active is None;res['partial_owner_payload']=owner.payload
 finally:k.close()
 # Closing poisoned facade should not confer a fresh authorisation on the
 # same unverified core, even if its native bank is still empty.
 z=None
 try:z=module.Kernel(rt,owner,s,p,emit=sink.append);res['poisoned_core_rebind']=dict(accepted=True)
 except (RuntimeError,ValueError,TypeError,AttributeError)as e:res['poisoned_core_rebind']=dict(accepted=False,error=str(e))
 if z is not None:z.close()
 rt.g11.source_scope=old;rt.close();return res

def exercise_init_fault(module):
 rt=runtime(module);s=roster(rt);p=module.Policy(enabled=True);owner=FakeFlat();old=rt.source.source_bpe;calls=[]
 def fault(c,src):
  calls.append(src.source_id);c.payload+=1
  if len(calls)==2:raise RuntimeError('simulated partial actual prewarm fault')
  return old(c,src)
 rt.source.source_bpe=fault;rt.g11.source_bpe=fault
 try:
  module.Kernel(rt,owner,s,p,emit=lambda _:None);raise AssertionError('prewarm fault must refuse')
 except RuntimeError as err:result=dict(init_fault=str(err),partial_owner_payload=owner.payload)
 rt.source.source_bpe=old;rt.g11.source_bpe=old
 try:z=module.Kernel(rt,owner,s,p,emit=lambda _:None);result['same_partial_core_accepted']=True;z.close()
 except RuntimeError as err:result.update(same_partial_core_accepted=False,refusal=str(err))
 z=module.Kernel(rt,FakeFlat(),s,p,emit=lambda _:None);result['fresh_other_core_accepted']=True;z.close();rt.close();return result

def audit(module):
 rt=runtime(module);s=roster(rt);sink=[];owner=FakeFlat();other=FakeFlat();p=module.Policy(enabled=True);k=module.Kernel(rt,owner,s,p,emit=sink.append);res={}
 try:
  # External owner mutation must not surface a seemingly current state.
  owner.payload=1;res['stale_state']=attempt(k.state);owner.payload=0
  rng=torch.get_rng_state().clone();torch.rand(1);res['stale_rng']=attempt(k.state);torch.set_rng_state(rng)
  scope=rt.g11.source_scope;rt.g11.source_scope=lambda *a,**kw:None;res['foreign_private_scope']=attempt(k.state);rt.g11.source_scope=scope
  z=[];t=threading.Thread(target=lambda:z.append(attempt(k.state)));t.start();t.join();res['cross_thread']=z[0]
  async def other_task():return attempt(k.state)
  res['cross_async_task']=asyncio.run(other_task())
  # Same-stamp policy swap and same-digest pointer swap must not be trusted.
  k.policy=module.Policy(enabled=True,source_mode='stock');res['public_policy_swap']=attempt(k.state);k.policy=p
  k.core=other;res['foreign_same_digest_owner']=attempt(k.state);res['foreign_stamp_equal']=attempt(lambda:k._stamp()==k._last);k.core=owner
  # Duplicate owner/runtime facade, even without scope, must be refused.
  z=None
  try:z=module.Kernel(rt,owner,s,p,emit=sink.append);res['duplicate_kernel_same_owner']=dict(accepted=True)
  except (RuntimeError,ValueError,TypeError,AttributeError)as e:res['duplicate_kernel_same_owner']=dict(accepted=False,error=str(e))
  if z is not None:z.close()
  rt2=runtime(module);z=None
  try:
   try:z=module.Kernel(rt2,owner,roster(rt2),p,emit=sink.append);res['same_core_other_runtime']=dict(accepted=True)
   except (RuntimeError,ValueError,TypeError,AttributeError)as e:res['same_core_other_runtime']=dict(accepted=False,error=str(e))
   if z is not None:z.close()
  finally:rt2.close()
 finally:k.close();rt.close()
 rt=runtime(module);s=roster(rt);old=rt.g11.source_scope;other=FakeFlat();p=module.Policy(enabled=True,experimental=True,source_mode='factorized_fixed');a=module.Kernel(rt,FakeFlat(),s,p,emit=lambda _:None);after_a=rt.g11.source_scope;b=None
 try:
  charts=a._charts;a._charts=copy.deepcopy(charts);res['same_digest_foreign_chart_mapping']=attempt(a.state);a._charts=charts
  try:b=module.Kernel(rt,other,s,p,emit=lambda _:None);res['duplicate_runtime_chart_owner']=dict(accepted=True,wrapper_replaced=rt.g11.source_scope is not after_a)
  except (RuntimeError,ValueError,TypeError,AttributeError)as e:res['duplicate_runtime_chart_owner']=dict(accepted=False,error=str(e))
  if b is not None:
   a.close();res['first_closed_other_lost_wrapper']=rt.g11.source_scope is old;b.close();res['final_donor_wrapper_leaked']=rt.g11.source_scope is not old
  else:a.close();res['final_donor_wrapper_leaked']=rt.g11.source_scope is not old
 finally:
  try:a.close()
  except RuntimeError:pass
  if b:
   try:b.close()
   except RuntimeError:pass
  rt.close()
 res['scope_fixture']=exercise_scope(module);res['init_fault_fixture']=exercise_init_fault(module);return res

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--reviewed',action='store_true');p.add_argument('--snapshot',type=Path);a=p.parse_args();random.seed(231);np.random.seed(231);torch.manual_seed(231);torch.set_num_threads(1);m=load_reviewed()if a.reviewed else v
 if a.snapshot:
  spec=importlib.util.spec_from_file_location('v23_snapshot',a.snapshot);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.DONOR=v.DONOR
 d=audit(m);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print({k:q.get('accepted')if isinstance(q,dict)else q for k,q in d.items()})
