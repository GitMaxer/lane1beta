import os,unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Q,Forward
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_adaptive_precision_jan01.cache import Policy,TOTAL,WORK
from .ticket import attach,detach
from .read import StaticReader,AdaptiveReader
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  o,cls.f,cls.p,cls.r=make(26611,96,'unstructured',48);a=Body.open(o,MPolicy(('sense',),26611,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:cheap_meta(p,self.g.policy,()).r);self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.y=spectrum(self.p0,self.l);self.rawy=self.y.astype(float)/(Q*np.sqrt(self.l.width));self.reader=StaticReader(self.g,32);self.pool=self.reader.pool;self.c=self.pool.common
 def manual(self):
  attach(self.pool,self.x);self.pool.begin();f,inv,_=self.c.get(self.ss,self.l.width,self.l.seed);r=inv@self.rawy;return f,inv,r
 def close_manual(self):self.pool.end();detach(self.pool)
 def test_actual_read_one_python_proof_and_ticket(self):
  self.assertEqual(self.reader.read_batch(self.x,self.ks),self.base);s=self.c.stats;self.assertEqual(s['stream_independent_proofs'],1);self.assertEqual(s['ticket_issued'],1);self.assertEqual(s['ticket_reused'],1);self.assertIsNone(self.pool.ticket_active);self.assertIsNone(self.pool.ticket_anchor);self.assertLessEqual(self.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_one_use_then_exact_ordinary(self):
  f,i,r=self.manual()
  try:
   self.assertIsNotNone(f.ticket.proof);self.assertTrue(np.array_equal(f@r,self.rawy));self.assertIsNone(f.ticket.proof);self.assertTrue(f.ticket.spent);self.assertTrue(np.array_equal(f@r,self.rawy));self.assertEqual(self.c.stats['ticket_reused'],1);self.assertEqual(self.c.stats['ticket_forward_ordinary'],1)
  finally:self.close_manual()
 def test_exact_vector_mismatch_burns(self):
  f,i,r=self.manual()
  try:
   v=r.copy();v[0]+=1/Q;expected=self.l.forward_int(np.rint(v*Q).astype(np.int64)).astype(float)/(Q*np.sqrt(self.l.width));self.assertTrue(np.array_equal(f@v,expected));self.assertEqual(self.c.stats.get('ticket_reused',0),0);self.assertEqual(self.c.stats['ticket_consume_refused'],1);self.assertIsNone(f.ticket.proof)
  finally:self.close_manual()
 def test_tampered_output_seal_refused(self):
  f,i,r=self.manual()
  try:f.ticket.proof=replace(f.ticket.proof,y=bytes(len(f.ticket.proof.y)));self.assertTrue(np.array_equal(f@r,self.rawy));self.assertEqual(self.c.stats.get('ticket_reused',0),0);self.assertEqual(self.c.stats['ticket_consume_refused'],1)
  finally:self.close_manual()
 def test_pending_cut_change_refuses_exact_ticket(self):
  f,i,r=self.manual()
  try:
   self.g.pending=object()
   try:self.assertTrue(np.array_equal(f@r,self.rawy));self.assertEqual(self.c.stats.get('ticket_reused',0),0);self.assertEqual(self.c.stats['ticket_consume_refused'],1)
   finally:self.g.pending=None
  finally:self.close_manual()
 def test_next_get_invalidates_old_nonce(self):
  f,i,r=self.manual()
  try:
   f2,i2,_=self.c.get(self.ss,self.l.width,self.l.seed);self.assertIsNone(f.ticket.proof)
   with self.assertRaises(ValueError):f@r
   r2=i2@self.rawy;self.assertTrue(np.array_equal(f2@r2,self.rawy));self.assertEqual(self.c.stats['ticket_reused'],1)
  finally:self.close_manual()
 def test_detach_clears_escaped_ticket(self):
  f,i,r=self.manual();self.assertIsNotNone(f.ticket.proof);self.close_manual();self.assertIsNone(f.ticket.proof)
  with self.assertRaises(ValueError):f@r
 def test_malformed_vector_invalidates(self):
  f,i,r=self.manual()
  try:
   with self.assertRaises(ValueError):f@np.zeros(len(r)-1)
   self.assertIsNone(f.ticket.proof);self.assertTrue(f.ticket.spent)
  finally:self.close_manual()
 def test_forged_issuer_refused(self):
  attach(self.pool,self.x);self.pool.begin()
  try:
   f,i,_=self.c.get(self.ss,self.l.width,self.l.seed);x=np.zeros(self.l.r,dtype=np.int64);self.assertFalse(f.ticket.issue(object(),self.l,x,self.y,0));self.assertIsNone(f.ticket.proof);self.assertTrue(f.ticket.spent)
  finally:self.close_manual()
 def test_false_native_output_python_fallback_no_ticket(self):
  with patch('experiments.knowledge_core_unification.purple_stream_walsh_jan01.kernel.Kernel.adjoint',return_value=np.zeros(self.l.r,dtype=np.int64)),patch('experiments.knowledge_core_unification.purple_stream_walsh_jan01.kernel.Kernel.forward',return_value=self.y):self.assertEqual(self.reader.read_batch(self.x,self.ks),self.base)
  self.assertEqual(self.c.stats['stream_python_fallback'],1);self.assertEqual(self.c.stats.get('ticket_reused',0),0);self.assertEqual(self.c.stats.get('ticket_issued',0),0)
 def test_real_source_no_ticket_and_old_stale(self):
  self.assertEqual(self.reader.read_batch(self.x,self.ks),self.base);n=self.c.stats['ticket_reused'];ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=self.reader.controlled(lambda:self.a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(self.c.stats['ticket_reused'],n);self.assertIsNone(self.pool.ticket_anchor);self.assertEqual(self.reader.read_batch(self.x,self.ks),tuple(('stale_or_pending',None)for _ in self.ks))
 def test_actual_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=StaticReader(a.gate,64);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.ks),tuple(('stale_or_pending',None)for _ in self.ks));self.assertIsNone(r.pool.ticket_anchor)
 def test_guarded_cut_exact_full_entry_final_same(self):
  self.pool.ticket_mode='cut';self.assertEqual(self.reader.read_batch(self.x,self.ks),self.base);self.assertEqual(self.c.stats['ticket_reused'],1);self.assertEqual(self.c.stats['stream_independent_proofs'],1)
 def test_guarded_cut_pending_and_nonce(self):
  self.pool.ticket_mode='cut';self.test_pending_cut_change_refuses_exact_ticket()
 def test_guarded_cut_actual_owner_epoch_change(self):
  self.pool.ticket_mode='cut';self.test_real_source_no_ticket_and_old_stale()
 def test_guarded_cut_full_content_check_still_mandatory(self):
  self.pool.ticket_mode='cut';old=self.p0.payload
  try:
   object.__setattr__(self.p0,'payload',bytes(len(old)));self.assertTrue(all(s in ('stale_or_pending','interference')for s,_ in self.reader.read_batch(self.x,self.ks)));self.assertEqual(self.c.stats.get('ticket_reused',0),0)
  finally:object.__setattr__(self.p0,'payload',old)
if __name__=='__main__':unittest.main()
