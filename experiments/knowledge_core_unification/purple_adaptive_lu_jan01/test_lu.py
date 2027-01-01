import unittest,json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .lu import selected_lu,PRIMES,row_bytes
from .read import AdaptiveReader,Demand,Policy,geometry_shape,bin_id,DEMAND_BUDGET
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25531,24,'unstructured',12);a=Body.open(b,MPolicy(('sense',),25531,'geo',True,lattice_bits=40),1<<20,cache_budget=224<<10,pair_budget=64<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.k=(min(self.p0.slots,key=lambda s:len(s.indices())).key,);self.l,self.co=geometry_shape(self.p0,self.g.policy,self.k);self.assertIsNotNone(self.l);self.assertLessEqual(2*len(self.co),self.l.r)
 def reader(self,t=3):return AdaptiveReader(self.g,Policy(((bin_id(self.l.r,len(self.co)),True,t),)))
 def test_exact_selected_lu(self):
  G=np.array([[4,1,1],[1,3,1],[1,1,5]],dtype=np.int64);cs=(0,2)
  for p in PRIMES:r=selected_lu(G,p,cs);self.assertTrue(np.array_equal(((G%p)@r.T)%p,np.eye(3,dtype=np.int64)[:,list(cs)]))
 def test_modular_singular(self):
  p=PRIMES[0];G=np.array([[p,0],[0,1]],dtype=np.int64)
  with self.assertRaises(ValueError):selected_lu(G,p,(0,))
 def test_policy_demand_before_outcomes(self):
  r=self.reader(3);base=self.x.read_batch(self.k)
  for _ in range(2):self.assertEqual(r.read_batch(self.x,self.k),base)
  self.assertEqual(r.stats['why_unamortized_or_uncalibrated'],2);self.assertEqual(r.cache.stats['lu_build'],0);self.assertEqual(r.read_batch(self.x,self.k),base);self.assertEqual(r.stats['why_predicted_amortized'],1);self.assertEqual(r.cache.stats['lu_build'],1)
  self.assertEqual(r.read_batch(self.x,self.k),base);self.assertEqual(r.stats['why_cached_selected'],1);self.assertLessEqual(r.cache.bytes,r.cache.budget)
 def test_unknown_dense_full(self):
  r=AdaptiveReader(self.g,Policy(()));self.assertEqual(r.read_batch(self.x,self.k),self.x.read_batch(self.k));self.assertEqual(r.stats['path_full'],1);ks=tuple(s.key for s in self.p0.slots);self.assertEqual(r.read_batch(self.x,ks),self.x.read_batch(ks));self.assertGreater(r.stats['why_dense'],0)
 def test_row_cache_corruption(self):
  r=self.reader(1);base=self.x.read_batch(self.k);self.assertEqual(r.read_batch(self.x,self.k),base);k,d=next(iter(r.cache.rows.items()));r.cache.rows[k]=replace(d,pin=b'0'*32);self.assertEqual(r.read_batch(self.x,self.k),base);self.assertGreater(r.cache.stats['invalid'],0)
 def test_demand_bound_and_reset(self):
  d=Demand();l=SimpleNamespace(signature='x');self.assertEqual(d.touch(l,(0,1),1),1);self.assertEqual(d.touch(l,(0,1),2),2);self.assertEqual(d.touch(l,(0,1),9),1)
  for i in range(128):d.touch(SimpleNamespace(signature=str(i)),(0,1),10+i)
  self.assertLessEqual(d.size(),DEMAND_BUDGET);self.assertGreater(d.stats['evict'],0)
 def test_same_m_epoch_stale(self):
  r=self.reader(1);old=self.x;self.assertEqual(r.read_batch(old,self.k),old.read_batch(self.k));weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');self.a.write(weak);self.assertEqual(self.g.issued.generation,old.generation);self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),));self.assertEqual(r.read_batch(self.g.issued,self.k),self.g.issued.read_batch(self.k))
 def test_missing_page_pin_no_fallback(self):
  r=self.reader();pin=self.g._page_pins.pop(id(self.p0));
  try:self.assertEqual(r.read_batch(self.x,self.k),(('interference',None),));self.assertEqual(r.stats['auth_refused'],1);self.assertEqual(r.stats['full_fallback'],0)
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_workspace_refusal_full_numeric_only(self):
  r=self.reader(1);r.cache.work=1;self.assertEqual(r.read_batch(self.x,self.k),self.x.read_batch(self.k));self.assertEqual(r.stats['full_fallback'],1)
 def test_pending_refusal(self):
  owner=type(self.a.owner).loads(self.a.owner.dumps());a=Body.open(owner,self.g.policy,self.g.allocation()['combined'],cache_budget=224<<10,pair_budget=64<<10,share_metadata=True);r=AdaptiveReader(a.gate,Policy(()));old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');self.assertEqual(a.write(ops).status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.k),(('stale_or_pending',None),))
 def test_normal_complete_proposal_unchanged(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=self.reader(1);r.read_batch(self.x,self.k);self.assertFalse(hasattr(r,'propose'));self.assertEqual(self.a.propose_batch((q,)).frames[0].wire(),z)
 def test_frozen_policy(self):
  x=json.loads(Path(__file__).with_name('dev_policy.json').read_text());p=Policy(tuple(tuple(r)for r in x['policy']));self.assertTrue(all(s in (25501,25503,25505)for s,*_ in x['dev']));self.assertEqual(p.rule(256,256),(False,None))
