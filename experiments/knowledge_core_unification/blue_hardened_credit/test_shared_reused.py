"""Bounded component-only tests for exact Blue04 research seam (no Flat A/B)."""
import asyncio,copy,hashlib,json,math,threading,unittest
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_update_projector
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256
from live_credit import LiveScope
from sidecar_audit_contract import teacher_inventory,paired_snapshot,verify_sidecar_snapshot

def fixture():
 torch.manual_seed(19)
 moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=8,seed=19,collect_telemetry=True)
 for col in moe.columns:
  col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
  col.dendrite.w_syn.zero_();col.dendrite.alpha.zero_();col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_();col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
  for category in range(4):col.w_ff.w_slow[8*category:8*(category+1),category]=5.
  col.w_rec.w_slow.zero_();col.w_fb.w_slow.zero_()
 loop=SpikingLanguageLoop(moe,seed=20,learning_rate=.1);loop.ensure_tokens([0,1,2]);Q=torch.ones((loop.d_features,1),dtype=torch.float64)/math.sqrt(loop.d_features)
 return moe,loop,Q

def event(moe):
 out=moe.step(torch.eye(8)[0],learn=False);out.language_onset=True
 assert len(out.zone_event_frames)==1 and bool(out.combined_spikes.sum()>0)
 return out

def candidate_callback(scope,loop):
 return scope.update(loop.w_projector,torch.ones(loop.d_features),torch.ones(3),loop.learning_rate,optimizer='sgd',weight_decay=0.)

class LiveTests(unittest.TestCase):
 def test_actual_native_single_tick_all_arms_and_stock_parity(self):
  all_arms={}
  for arm in ('plain','stock','protected','norm_sham'):
   moe,l,Q=fixture();W0=l.w_projector.clone();records=[]
   if arm=='plain':out=event(moe);r=l.learn(out,0,[0,1,2],1.)
   else:
    with LiveScope(l,Q,arm,records.append) as s:
     self.assertIs(s.bound.__func__.__globals__['_update_projector'].__self__,s)
     self.assertIs(SpikingLanguageLoop._learn_token.__globals__['_update_projector'],_update_projector)
     out=event(moe)
     with s.teacher(out,0,0,'actual-native-component',1.):r=l.learn(out,0,[0,1,2],1.);s.result(r)
    self.assertEqual(len(records),1);self.assertTrue(records[0]['scored']);self.assertNotIn('_learn_token',vars(l))
   self.assertEqual(r['loss_status'],'scored');d=l.w_projector.double()-W0.double()
   all_arms[arm]=(data_sha256(l.export_state_dict()),data_sha256(moe.export_state_dict()),l.w_projector.clone(),float(d.norm()),float((Q.T@d).norm()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder)),records)
  plain,stock,proj,sham=(all_arms[k] for k in ('plain','stock','protected','norm_sham'))
  self.assertEqual(plain[:2],stock[:2]);self.assertTrue(torch.equal(plain[2],stock[2]))
  self.assertEqual(proj[1],sham[1]);self.assertEqual(stock[1],proj[1]);self.assertEqual(stock[5],proj[5]);self.assertEqual(stock[5],sham[5]);self.assertLess(proj[6][0]['ratio'],.999999)
  self.assertLess(proj[4],1e-6);self.assertGreater(sham[4],1e-6);self.assertAlmostEqual(proj[3],sham[3],places=6)
  print('actual physical component rounded W motion (norm, protected score displacement):',{k:(x[3],x[4])for k,x in all_arms.items()})
 def test_foreign_thread_direct_and_stale_refuse_then_native_accepts(self):
  m,l,Q=fixture();s=LiveScope(l,Q,'protected',lambda r:None);before=l.w_projector.clone()
  with s:
   with self.assertRaises(RuntimeError):candidate_callback(s,l)
   out=event(m)
   with s.teacher(out,0,0,'actual-native-component',1.):
    with self.assertRaises(RuntimeError):candidate_callback(s,l)
    errors=[]
    def foreign():
     try:candidate_callback(s,l)
     except RuntimeError as exc:errors.append(str(exc))
    th=threading.Thread(target=foreign);th.start();th.join()
    self.assertEqual(len(errors),1);self.assertIn('foreign',errors[0]);self.assertTrue(torch.equal(before,l.w_projector))
    r=l.learn(out,0,[0,1,2],1.);s.result(r)
   after=l.w_projector.clone()
  with self.assertRaises(RuntimeError):candidate_callback(s,l)
  self.assertTrue(torch.equal(after,l.w_projector));self.assertNotIn('_learn_token',vars(l))
  with self.assertRaises(RuntimeError):
   with s:pass
 def test_foreign_async_task_refuses_under_active_same_thread_teacher(self):
  async def scenario():
   m,l,Q=fixture();s=LiveScope(l,Q,'stock',lambda r:None);before=l.w_projector.clone()
   with s:
    out=event(m)
    with s.teacher(out,0,0,'actual-native-component',1.):
     async def other_task():
      with self.assertRaisesRegex(RuntimeError,'foreign'):candidate_callback(s,l)
     await asyncio.create_task(other_task());self.assertTrue(torch.equal(before,l.w_projector))
     r=l.learn(out,0,[0,1,2],1.);s.result(r)
   self.assertFalse(torch.equal(before,l.w_projector))
  asyncio.run(scenario())
 def test_direct_call_after_real_encoder_receipt_rejected(self):
  m,l,Q=fixture();observer=self
  class Probe(LiveScope):
   def observed(self,*args,**kwargs):
    super().observed(*args,**kwargs);W=self.loop.w_projector.clone()
    with observer.assertRaisesRegex(RuntimeError,'call site'):candidate_callback(self,self.loop)
    observer.assertTrue(torch.equal(W,self.loop.w_projector))
  records=[]
  with Probe(l,Q,'protected',records.append) as s:
   out=event(m)
   with s.teacher(out,0,0,'actual-native-component',1.):r=l.learn(out,0,[0,1,2],1.);s.result(r)
  self.assertEqual(len(records),1)
 def test_atomic_enter_failure_and_unsupported_controls(self):
  m,l,Q=fixture();before=l.w_projector.clone()
  class Failing(LiveScope):
   def _validate_binding(self,ns):raise RuntimeError('injected after native clone install')
  s=Failing(l,Q,'stock',lambda r:None)
  with self.assertRaisesRegex(RuntimeError,'injected'):
   with s:pass
  self.assertNotIn('_learn_token',vars(l));self.assertFalse(s.active);self.assertIsNone(s._execution);self.assertTrue(torch.equal(before,l.w_projector));self.assertIs(SpikingLanguageLoop._learn_token.__globals__['_update_projector'],_update_projector)
  l.projector_optimizer='rmsprop'
  with self.assertRaisesRegex(RuntimeError,'unsupported'):
   with LiveScope(l,Q,'stock',lambda r:None):pass
  self.assertNotIn('_learn_token',vars(l));self.assertTrue(torch.equal(before,l.w_projector))
 def test_q_snapshot_and_gain_negative_before_native_write(self):
  m,l,Q=fixture();s=LiveScope(l,Q,'stock',lambda r:None);Q.zero_();self.assertGreater(float(s.Q.norm()),.99);before=l.w_projector.clone()
  with s:
   out=event(m)
   with self.assertRaisesRegex(RuntimeError,'unsupported'):
    with s.teacher(out,0,0,'bad-gain',float('nan')):pass
   self.assertTrue(torch.equal(before,l.w_projector))
   with torch.no_grad():s.Q.zero_()
   with self.assertRaisesRegex(RuntimeError,'changed protected'):
    with s.teacher(out,0,0,'bad-span',1.):pass
   self.assertTrue(torch.equal(before,l.w_projector))
 def test_complete_prefix_and_exact_sidecar_parity_gates(self):
  cases=[dict(key=f'train-{i}',split='train')for i in range(16)]+[dict(key=f'heldout-{i}',split='heldout')for i in range(8)]
  teacher=[dict(key=x['key'])for x in cases];self.assertTrue(teacher_inventory(cases,teacher,[]));self.assertFalse(teacher_inventory(cases,teacher[:-1],[]));self.assertFalse(teacher_inventory(cases,teacher[:-1]+teacher[:1],[]));self.assertFalse(teacher_inventory(cases,teacher,[{'key':'fail'}]))
  arm=dict(status='COMPLETE',anchor='anchor',A=dict(owner='owner',W='W',rows=16,sidecar_sha='f'*64),basis=dict(basis_sha='basis'))
  arms={k:copy.deepcopy(arm)for k in ('stock','protected','norm_sham')};self.assertTrue(paired_snapshot(arms));arms['protected']['A']['sidecar_sha']='0'*64;self.assertFalse(paired_snapshot(arms));arms['protected']=copy.deepcopy(arm);arms['stock']['status']='FAIL';self.assertFalse(paired_snapshot(arms))
 def test_sidecar_snapshot_rehash_actual_source_rows(self):
  import numpy as np
  from types import SimpleNamespace
  from run_native import all_sources,sidecar_snapshot,sw
  from pilot_scope import Registry,PoleRow
  A,B,truth=all_sources();train=[x for x in A if x.split=='train'];self.assertEqual(len(train),16)
  cases=[dict(key=x.source_id,split=x.split,prompt=x.prompt,source_role=x.requested_role)for x in A+B]
  reg=Registry();r=sw.fs.receipt(train[0],train[0].selected(),sw.LiteralOccurrence);reg.add(r);q=np.zeros(64,dtype=np.float32);q[0]=1
  owner=SimpleNamespace(registry=reg,rows=(PoleRow(r,q),))
  records,h=sidecar_snapshot(owner);a=dict(rows=1,sidecar_records=records,sidecar_sha=h);self.assertTrue(verify_sidecar_snapshot(cases,a))
  def rehash(z):z['sidecar_sha']=hashlib.sha256(json.dumps(z['sidecar_records'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  b=copy.deepcopy(a);b['sidecar_records'][0]['q_bytes']='00'*256;rehash(b);self.assertFalse(verify_sidecar_snapshot(cases,b));b['sidecar_records'][0]['q_sha']=hashlib.sha256(bytes(256)).hexdigest();rehash(b);self.assertFalse(verify_sidecar_snapshot(cases,b))
  b=copy.deepcopy(a);b['sidecar_records'][0]['identity']='wrong';rehash(b);self.assertFalse(verify_sidecar_snapshot(cases,b))
  reg.revoke(r.occurrence_id);records,h=sidecar_snapshot(owner);self.assertFalse(verify_sidecar_snapshot(cases,dict(rows=1,sidecar_records=records,sidecar_sha=h)))
if __name__=='__main__':unittest.main(verbosity=2)
