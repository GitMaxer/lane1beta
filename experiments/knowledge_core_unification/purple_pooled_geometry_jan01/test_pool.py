import unittest,json
from pathlib import Path
from types import SimpleNamespace
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_adaptive_lu_jan01.read import Policy,geometry_shape,bin_id
from .read import PooledReader,ExactBudgetFullReader,cheap_meta,full_estimate
from .pool import CheapDemand,TOTAL,WORK,DEMAND
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25631,24,'unstructured',12);a=Body.open(b,MPolicy(('sense',),25631,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.k=(min(self.p0.slots,key=lambda s:len(s.indices())).key,);self.m=cheap_meta(self.p0,self.g.policy,self.k)
 def reader(self,t=1):return PooledReader(self.g,Policy(((bin_id(self.m.r,len(self.m.coords)),True,t),)))
 def assert_bound(self,r):
  a=r.pool.accounting();self.assertLessEqual(a['actual_aux_heap'],TOTAL);self.assertLessEqual(a['modeled'],TOTAL);self.assertLessEqual(a.get('modeled_work_peak',0),WORK);self.assertLessEqual(a.get('modeled_resident_plus_work_peak',0),TOTAL+WORK)
 def test_cheap_meta_exact_signature(self):
  for p in self.x.pages:
   for ks in (tuple(s.key for s in p.slots[:1]),tuple(s.key for s in p.slots)):
    l,co=geometry_shape(p,self.g.policy,ks);m=cheap_meta(p,self.g.policy,ks);self.assertEqual(m.coords,co)
    if l is not None:self.assertEqual((m.signature,m.r,m.q,m.width,m.layout_bytes),(l.signature,l.r,l.q,l.width,l.bytes()))
 def test_exact_pooled_resident_and_policy_unchanged(self):
  cap=self.g.combined_budget;visible=self.g.cache.budget;r=self.reader();base=self.x.read_batch(self.k);self.assertEqual(r.read_batch(self.x,self.k),base);self.assertGreater(r.rows.bytes,0);self.assert_bound(r);self.assertEqual(self.g.cache.budget,visible);self.assertEqual(self.g.combined_budget,cap);self.assertTrue(self.x.current());self.assertEqual(r.read_batch(self.x,self.k),base);self.assert_bound(r)
 def test_cold_expands_full_pool(self):
  r=self.reader();r.read_batch(self.x,self.k);before=self.g.cache.factor_budget;self.assertGreater(r.rows.bytes,0);r.cold();self.assertEqual(r.rows.bytes,0);self.assertGreater(self.g.cache.factor_budget,before);self.assert_bound(r)
 def test_dense_numeric_full_no_allocation(self):
  r=self.reader();ks=tuple(s.key for s in self.p0.slots);self.assertEqual(r.read_batch(self.x,ks),self.x.read_batch(ks));self.assertEqual(r.stats['why_dense'],1);self.assertEqual(r.rows.bytes,0);self.assert_bound(r)
 def test_strict_work_bound(self):
  r=self.reader();
  with self.assertRaises(ValueError):r.pool.charge_work(WORK,1)
  r.pool.finish_call();self.assertTrue(self.x.current())
 def test_exact_budget_full_control(self):
  r=ExactBudgetFullReader(self.g);self.assertEqual(r.read_batch(self.x,self.k),self.x.read_batch(self.k));self.assert_bound(r)
 def test_demand_actual_bound(self):
  d=CheapDemand()
  for i in range(128):d.touch(SimpleNamespace(signature=str(i)),(0,1),i)
  d.trim();self.assertLessEqual(d.size(),DEMAND);self.assertGreater(d.stats['evict'],0)
 def test_same_m_epoch_source_guard(self):
  r=self.reader();old=self.x;self.assertEqual(r.read_batch(old,self.k),old.read_batch(self.k));weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');r.before_source();self.a.write(weak);r.after_source();self.assertEqual(old.generation,self.g.issued.generation);self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),));base=self.g.issued.read_batch(self.k);self.assertEqual(r.read_batch(self.g.issued,self.k),base);self.assert_bound(r)
 def test_missing_page_pin_no_fallback(self):
  r=self.reader();pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertEqual(r.read_batch(self.x,self.k),(('interference',None),));self.assertEqual(r.stats['auth_refused'],1);self.assertEqual(r.stats['full_fallback'],0)
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_pending_memory(self):
  o=type(self.a.owner).loads(self.a.owner.dumps());a=Body.open(o,self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=PooledReader(a.gate,Policy(()));old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');r.before_source();v=a.write(ops);r.after_source();self.assertEqual(v.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),));self.assert_bound(r)
 def test_unchanged_complete_proposal(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=self.reader();r.read_batch(self.x,self.k);self.assertEqual(self.a.propose_batch((q,)).frames[0].wire(),z);r.pool.audit();self.assert_bound(r)

 def test_external_direct_reader_requires_explicit_audit(self):
  r=self.reader();r.read_batch(self.x,self.k);self.x.read_batch(tuple(s.key for s in self.p0.slots));before=r.pool.actual()
  r.pool.audit();self.assertGreaterEqual(r.pool.accounting()['pretrim_aux_peak'],before);self.assert_bound(r)
