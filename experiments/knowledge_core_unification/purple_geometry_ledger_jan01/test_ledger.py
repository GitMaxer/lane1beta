import unittest,json
from collections import OrderedDict
from pathlib import Path
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_adaptive_lu_jan01.read import Policy,bin_id
from ..purple_pooled_geometry_jan01.read import cheap_meta
from .read import LedgerReader
from .ledger import TOTAL,WORK
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25731,24,'unstructured',12);a=Body.open(b,MPolicy(('sense',),25731,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.k=(min(self.p0.slots,key=lambda s:len(s.indices())).key,);self.m=cheap_meta(self.p0,self.g.policy,self.k);self.base=self.x.read_batch(self.k);self.ks=tuple(s.key for s in self.p0.slots);self.dense=self.x.read_batch(self.ks)
 def reader(self,t=1):return LedgerReader(self.g,Policy(((bin_id(self.m.r,len(self.m.coords)),True,t),)))
 def bound(self,r):
  q=r.pool.accounting();self.assertLessEqual(q['actual_aux_heap'],q['charged']);self.assertLessEqual(q['charged'],TOTAL);self.assertLessEqual(q.get('modeled_work_peak',0),WORK)
 def test_exact_row_full_hot(self):
  r=self.reader();self.assertEqual(r.read_batch(self.x,self.k),self.base);self.assertEqual(r.read_batch(self.x,self.ks),self.dense)
  for i in range(35):self.assertEqual(r.read_batch(self.x,self.k),self.base)
  self.assertGreater(r.pool.stats['charge_reuse'],0);self.assertGreaterEqual(r.pool.stats['audits'],2);self.bound(r)
 def test_untracked_raw_read_retires(self):
  r=self.reader();r.read_batch(self.x,self.k);old=r.pool.charged();z=self.x.read_batch(self.ks);self.assertTrue(all(s=='interference'for s,_ in z));self.assertTrue(r.pool.retired);self.assertEqual(old,r.pool.charged());self.assertEqual(r.read_batch(self.x,self.k),(('interference',None),));r.requalify();self.assertEqual(r.read_batch(self.x,self.k),self.base);self.bound(r)
 def test_raw_lru_mutation_retires(self):
  r=self.reader();r.read_batch(self.x,self.ks)
  with self.assertRaises(ValueError):self.g.cache.entries.clear()
  self.assertTrue(r.pool.retired);r.requalify();self.assertEqual(r.read_batch(self.x,self.ks),self.dense)
 def test_reflection_divergence_detected(self):
  r=self.reader();r.read_batch(self.x,self.ks);m=self.g.cache.entries;OrderedDict.__setitem__(m,'foreign',b'corrupt');r.pool.retire('test explicit independent audit')
  with self.assertRaises(ValueError):r.requalify()
  self.assertTrue(r.pool.retired);self.assertFalse(r.pool.opened)
 def test_same_m_epoch_and_controlled_source(self):
  r=self.reader();weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');old=self.x;v=r.controlled(lambda:self.a.write(weak));self.assertEqual(v.status,'source_and_memory_current');self.assertEqual(old.generation,self.g.issued.generation);self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),));self.assertEqual(r.read_batch(self.g.issued,self.k),self.base);self.bound(r)
 def test_no_hidden_source_page_fallback(self):
  r=self.reader();pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertEqual(r.read_batch(self.x,self.k),(('interference',None),))
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_pending_exact_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=LedgerReader(a.gate,Policy(()));old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),));self.bound(r)
 def test_controlled_proposal_wire(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=self.reader();self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z);self.bound(r)
 def test_cold_releases_geometry(self):
  r=self.reader();r.read_batch(self.x,self.ks);self.assertGreater(r.gate.cache.bytes,0);r.cold();self.assertEqual(r.gate.cache.bytes,0);self.assertEqual(r.rows.bytes,0);self.bound(r)
 def test_per_entry_charge_and_capacity(self):
  r=self.reader();p=r.pool;p.begin();m=r.gate.cache.pairs.entries
  try:
   # Use fixed valid immutable tuple shape; these mock entries are only
   # accountant stress, never admitted as numeric factors/answers.
   for i in range(1024):
    k=i.to_bytes(32,'little');v=(0,bytes(1024),bytes(32),1096);m[k]=v;m.owner.bytes+=v[-1]
    self.assertLessEqual(p.charged(),TOTAL)
   self.assertGreater(p.stats['ledger_cross_evict'],0);p.deep_audit()
  finally:p.end()
  self.bound(r)
 def test_foreign_thread_cannot_use_open_scope(self):
  from concurrent.futures import ThreadPoolExecutor
  r=self.reader();r.pool.begin()
  try:
   with ThreadPoolExecutor(1)as ex:
    z=ex.submit(self.x.read_batch,self.ks).result()
    self.assertTrue(all(s=='stale_or_pending'for s,_ in z))
    with self.assertRaises(ValueError):ex.submit(self.g.cache.get,(),256,25731).result()
   self.assertTrue(r.pool.retired)
  finally:r.pool.opened=False
  r.requalify();self.assertEqual(r.read_batch(self.x,self.ks),self.dense)
 def test_replaced_cache_refused(self):
  from ..purple_integer_residual_jan01.decoder import IntegerCache
  r=self.reader();self.g.cache=IntegerCache(TOTAL,96<<10);self.assertEqual(r.read_batch(self.x,self.k),(('interference',None),));self.assertTrue(r.pool.retired)
 def test_strict_work_bound(self):
  r=self.reader()
  with self.assertRaises(ValueError):r.pool.charge_work(WORK,1)
  r.pool.finish_call();self.assertTrue(self.x.current())
if __name__=='__main__':unittest.main()
