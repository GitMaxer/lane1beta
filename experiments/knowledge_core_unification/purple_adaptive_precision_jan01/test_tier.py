import os,unittest
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,IntegerCache
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_packed_factor_jan01.audit import verify,witness
from ..purple_packed_factor_jan01.inverse import Checked
from .cache import Policy,TOTAL,WORK,budget_estimate,WINDOW
from .read import Reader
@unittest.skipUnless(os.environ.get('PURPLE_GRAM_LIB')and os.environ.get('PURPLE_PACKED_LIB'),'explicit local exact Gram and packed kernels')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  o,cls.f,cls.p,cls.r=make(26411,96,'unstructured',48);a=Body.open(o,MPolicy(('sense',),26411,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.pages=sorted(self.x.pages,key=lambda p:-cheap_meta(p,self.g.policy,tuple(s.key for s in p.slots)).r);self.keys=[p.slots[0].key for p in self.pages];self.base={k:self.x.read_batch((k,))for k in self.keys};self.reader=Reader(self.g,Policy('tier',8,8));self.c=self.reader.pool.common
 def read(self,k):self.assertEqual(self.reader.read_batch(self.x,(k,)),self.base[k])
 def test_single_hot_fp64_exact_and_no_content_history(self):
  for _ in range(20):self.read(self.keys[0])
  self.assertEqual(self.c.pressure,'fit64');self.assertEqual(len(self.c.history),WINDOW);self.assertEqual(self.c.stats['builds'],1);self.assertEqual(self.c.stats['fp64_hits'],19);self.assertTrue(all(type(i[0])is str and len(i)==5 and all(type(j)is int for j in i[1:]) for i in self.c.history));self.assertLessEqual(self.reader.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_controlled_downgrade_and_independent_proof(self):
  self.read(self.keys[0]);k,old=next(iter(self.c.entries.items()));logs=[];self.c.observer=lambda z,kind:logs.append(witness(z,kind));self.reader.pool.begin();self.c.begin_scope('read')
  try:
   z=self.c.change(k,old,32);self.c.replace(k,old,z);self.assertEqual(self.c.entries[k].precision,32);self.assertEqual(self.c.remaining,0);self.assertEqual(z.gram_sha,old.gram_sha)
  finally:self.c.end_scope();self.reader.pool.end()
  self.c.observer=None;self.read(self.keys[0]);self.assertEqual(verify(logs)['verified'],1)
 def test_bad_gram_transition_refused_old_kept(self):
  self.read(self.keys[0]);k,old=next(iter(self.c.entries.items()));self.reader.pool.begin();self.c.begin_scope('read')
  try:
   with patch('experiments.knowledge_core_unification.purple_adaptive_precision_jan01.cache.gram_digest',return_value=b'0'*32):
    with self.assertRaises(ValueError):self.c.change(k,old,32)
   self.assertIs(self.c.entries[k],old);self.assertEqual(self.c.remaining,0)
  finally:self.c.end_scope();self.reader.pool.end()
  self.read(self.keys[0])
 def test_downgrade_upgrade_exact_same_parent(self):
  self.read(self.keys[0]);k,old=next(iter(self.c.entries.items()));self.reader.pool.begin();self.c.begin_scope('read')
  try:z=self.c.change(k,old,32);self.c.replace(k,old,z)
  finally:self.c.end_scope();self.reader.pool.end()
  for _ in range(12):self.read(self.keys[0])
  self.assertEqual(self.c.entries[k].precision,64);self.assertEqual(self.c.entries[k].parent,old.parent);self.assertGreaterEqual(self.c.stats['tier_upgrades'],1)
 def test_pressure_hysteresis_monotonic_bounded(self):
  s=self.c;cap=s.factor_budget;self.reader.pool.begin();s.begin_scope('read')
  try:
   s.observe(('a',100,512,cap//2,cap//4));self.assertEqual(s.pressure,'fit64');s.observe(('b',100,512,cap//2,cap//4));self.assertEqual(s.pressure,'fit32');s.observe(('c',100,512,cap//2,cap//4));s.observe(('d',100,512,cap//2,cap//4));self.assertEqual(s.pressure,'overflow')
   for _ in range(WINDOW+3):s.observe(('a',100,512,cap//2,cap//4))
   self.assertEqual(s.pressure,'fit64');self.assertEqual(len(s.history),WINDOW)
  finally:s.end_scope();self.reader.pool.end()
 def test_work_cap_transition_refusal(self):
  self.read(self.keys[0]);k,z=next(iter(self.c.entries.items()));self.reader.pool.begin();self.c.begin_scope('read')
  try:
   self.reader.pool.active_work=WORK
   with self.assertRaises(ValueError):self.c.change(k,z,32)
   self.assertIs(self.c.entries[k],z)
  finally:self.c.end_scope();self.reader.pool.end()
 def test_source_history_not_polluted_and_stale(self):
  self.read(self.keys[0]);old=list(self.c.history);ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=self.reader.controlled(lambda:self.a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(self.c.history,old);self.assertFalse(self.x.current());self.assertEqual(self.reader.read_batch(self.x,(self.keys[0],)),(('stale_or_pending',None),));self.assertEqual(self.c.history,old)
 def test_cold_resets_history_cap(self):
  self.read(self.keys[0]);self.reader.cold();self.assertEqual(self.c.history,[]);self.assertEqual(self.c.pressure,'fit64');self.assertEqual(len(self.c.entries),0);self.assertEqual(self.c.phase,'idle')
 def test_actual_cache_replaced_fails(self):
  self.g.cache=IntegerCache(TOTAL,0);self.assertEqual(self.reader.read_batch(self.x,(self.keys[0],)),(('interference',None),));self.assertTrue(self.reader.pool.retired)
 def test_many_real_pages_exact_actual_cap(self):
  for i in range(40):self.read(self.keys[i%min(5,len(self.keys))])
  ar=self.reader.pool.accounting();self.assertLessEqual(ar['actual_aux_heap'],ar['charged']);self.assertLessEqual(ar['charged'],TOTAL);self.assertLessEqual(self.c.stats['tier_transition_attempts'],40);self.assertEqual(self.c.stats.get('fp64_fallback',0),0)
 def test_pending_refuses_old(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=Reader(a.gate,Policy('tier',8,8));old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,(self.keys[0],)),(('stale_or_pending',None),))
if __name__=='__main__':unittest.main()
