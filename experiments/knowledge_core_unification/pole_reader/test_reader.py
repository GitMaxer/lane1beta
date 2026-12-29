import asyncio,threading,unittest
from dataclasses import replace
import numpy as np
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,PoleRow,capture_bank
from reader import ReadLease,FIELDS,_bank_digest
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.readout_math import ReadoutMath

def occ(word,tag,scope='scene',role='observed_subject',source_class='animal',revision=0,source=None):
 raw=('A '+word+' crosses bridge').encode();s=raw.index(word.encode());return LiteralOccurrence(scope,source or tag,revision,tag,raw,s,s+len(word.encode()),role,source_class,word)
class Test(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);self.r=Registry();self.scope=PilotScope(self.ro,self.r,capacity=8);self.q=torch.eye(64,dtype=torch.float32)[0];self.a=occ('fox','fox');self.b=occ('owl','owl');self.r.add(self.a);self.r.add(self.b);self.rows=();bank=capture_bank(self.ro)
  for w,ids,gain in ((self.a,[1,7],5.),(self.b,[1,7],1.)):
   staged=self.scope.stage(self.ro,bank,self.rows,w,self.q.numpy().copy(),ids,[],gain);self.assertIsNotNone(staged);self.assertTrue(self.scope.validate_stage(self.ro,bank,self.rows,staged));bank,self.rows=staged.bank,staged.rows
  for k in FIELDS:setattr(self.ro,k,getattr(bank,k).clone())
  self.sdr=ReadoutMath.compute_cortical_sdr2048([1,7],normalize=False)
 def tearDown(self):self.scope.close()
 def call(self,l,receipt=None,prompt=None,recent=None):return l.cleanup(self.ro,(prompt or (receipt.raw.decode()if receipt is not None else 'unscoped')),receipt,self.q,self.sdr,recent)
 def test_exact_duplicate_rival_and_explicit_row_resolver(self):
  before=_bank_digest(self.ro)
  with ReadLease(self.ro,self.scope,self.rows)as l:
   stock=self.call(l);self.assertEqual(stock.telemetry['row'],0);self.assertFalse(stock.authority)
   scoped=self.call(l,self.b);self.assertEqual(scoped.receipt.row,1);self.assertTrue(scoped.authority);self.assertFalse(scoped.execution_permitted);self.assertEqual(ReadoutMath.resolve_episode_pole(self.ro,scoped.vector)[0],0);self.assertEqual(l.resolve(self.ro,scoped.vector,scoped.receipt)[0],1)
   self.assertEqual(l.resolve(self.ro,scoped.vector,replace(scoped.receipt))[0],None) # forged equal dataclass not issued
   self.assertEqual(l.resolve(self.ro,torch.roll(scoped.vector,1),scoped.receipt)[0],None)
  self.assertEqual(_bank_digest(self.ro),before)
  with self.assertRaises(ValueError):l.resolve(self.ro,scoped.vector,scoped.receipt)
 def test_unknown_revoked_conflict_wrong_prompt_and_epoch(self):
  before=_bank_digest(self.ro)
  with ReadLease(self.ro,self.scope,self.rows)as l:
   unknown=occ('tiger','unknown');self.r.add(unknown);self.assertEqual(self.call(l,unknown).status,'NO_AUTHORITY')
   self.assertEqual(self.call(l,self.b,prompt=self.a.raw.decode()).status,'NO_AUTHORITY')
   good=self.call(l,self.b);self.r.revoke(self.b.occurrence_id);self.assertEqual(self.call(l,self.b).status,'NO_AUTHORITY');self.assertIsNone(l.resolve(self.ro,good.vector,good.receipt)[0])
   new=occ('owl','new');self.r.add(new);self.assertEqual(self.call(l,new).reason,'no_current_witnessed_row')
   conflict=occ('fox','fox_conflict',role='object',source=self.a.source_id);self.r.add(conflict);self.assertEqual(self.call(l,self.a).status,'NO_AUTHORITY')
   self.assertEqual(self.call(l,None).status,'STOCK_NO_WITNESS')
  self.assertEqual(_bank_digest(self.ro),before)
 def test_multiple_current_literals_same_role_refuse(self):
  raw=b'A fox and owl cross bridge';a=LiteralOccurrence('scene','multi',0,'multi-fox',raw,2,5,'observed_subject','animal','fox');b=LiteralOccurrence('scene','multi',0,'multi-owl',raw,10,13,'observed_subject','animal','owl');self.r.add(a);self.r.add(b);self.assertTrue(self.r.current(a)and self.r.current(b))
  with ReadLease(self.ro,self.scope,self.rows)as l:
   self.assertEqual(self.call(l,a).reason,'ambiguous_multiple_current_input_literals')
   self.assertEqual(self.call(l,b).reason,'ambiguous_multiple_current_input_literals')
 def test_same_key_native_tie_and_cross_scope_recent_refuse(self):
  # Constructive tie fixture: two authorized same-key rows with exact equal
  # geometry and SDR. Real writer would merge; this is a read corruption guard.
  para=occ('fox','fox-para');self.r.add(para);q=self.rows[0].query
  self.rows=self.rows+(PoleRow(para,q),)
  for k in FIELDS[:3]:setattr(self.ro,k,torch.cat([getattr(self.ro,k),getattr(self.ro,k)[0:1].clone()],0))
  with ReadLease(self.ro,self.scope,self.rows)as l:
   self.assertEqual(self.call(l,self.a).reason,'ambiguous_native_same_key_top_score')
   self.assertEqual(self.call(l,self.b,recent=[self.q]).reason,'cross_scope_recent_habituation_not_qualified')
 def test_source_geometry_below_native_primary_refuses(self):
  with ReadLease(self.ro,self.scope,self.rows)as l:
   q=torch.eye(64)[63];d=l.cleanup(self.ro,self.a.raw.decode(),self.a,q,self.sdr);self.assertEqual(d.reason,'native_primary_support_below_threshold');self.assertIsNone(d.receipt);self.assertTrue(torch.equal(q,d.vector))
 def test_actual_syntax_resonance_and_cache_free_missing_trace(self):
  with ReadLease(self.ro,self.scope,self.rows)as l:
   d=self.call(l,self.b);near=torch.nn.functional.normalize(d.vector+.02*torch.eye(64)[1],dim=0);far=torch.eye(64)[63]
   self.assertEqual(l.resolve(self.ro,near,d.receipt)[0],None) # strict source vector receipt
   self.assertEqual(l.resolve_transformed(self.ro,d.vector,near,d.receipt)[0],1)
   self.assertIsNone(l.resolve_transformed(self.ro,d.vector,far,d.receipt)[0])
   ctx=l.apical_context(self.ro,d.vector,near,d.receipt);self.assertEqual(ctx['pole_idx'],1);self.assertEqual(ctx['trace_status'],'missing');self.assertEqual(ctx['trace'],[])
   self.assertEqual(l.apical_context(self.ro,d.vector,far,d.receipt)['trace_status'],'no_authority')
   # Explicit actual trace bank change invalidates this captured read lease.
   self.ro.w_episode_trace=torch.full((2,8),-1,dtype=torch.int32);self.ro.w_episode_trace_len=torch.zeros(2,dtype=torch.int32)
   self.assertEqual(l.apical_context(self.ro,d.vector,near,d.receipt)['reason'],'native_trace_changed_since_lease')
 def test_foreign_owner_thread_task_and_bank_change(self):
  with ReadLease(self.ro,self.scope,self.rows)as l:
   other=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19)
   with self.assertRaises(ValueError):l.cleanup(other,self.a.raw.decode(),self.a,self.q,self.sdr)
   failure=[]
   def f():
    try:self.call(l,self.b)
    except ValueError:failure.append(True)
   t=threading.Thread(target=f);t.start();t.join();self.assertEqual(failure,[True])
   async def a():
    with self.assertRaises(ValueError):self.call(l,self.b)
   asyncio.run(a())
   self.ro.w_ca3_salience[0]+=1
   with self.assertRaises(ValueError):self.call(l,self.b)
 def test_nonpositive_native_usage_refuses_before_ranking(self):
  self.ro.sdr_column_usage[0]=0
  with self.assertRaises(ValueError):ReadLease(self.ro,self.scope,self.rows)
if __name__=='__main__':unittest.main()
