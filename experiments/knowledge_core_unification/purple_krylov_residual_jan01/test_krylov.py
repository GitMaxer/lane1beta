import os,unittest
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .solver import Operator,integer_candidate
from .native import NativeOperator
from .read import Reader,Policy,RankPin,Solve,TOTAL
from .rank_audit import audit_current,full_rank_mod,PRIMES
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25831,32,'unstructured',16);a=Body.open(b,MPolicy(('sense',),25831,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);self.meta=cheap_meta(self.p0,self.g.policy,self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.l=Layout.from_slots(shape(self.p0.slots,bits),self.p0.width,self.g.policy.seed);self.y=spectrum(self.p0,self.l)
 def test_exact_numpy_candidate(self):
  x=integer_candidate(self.l,self.y);self.assertEqual(x.dtype,np.int64);self.assertTrue(np.array_equal(self.l.forward_int(x),self.y));self.assertTrue(np.max(np.abs(x))<=Q)
 @unittest.skipUnless(os.environ.get('PURPLE_KRYLOV_LIB'),'explicit local kernel build required')
 def test_native_operator_precision_and_exact_candidate(self):
  a=Operator(self.l);b=NativeOperator(self.l);rng=np.random.default_rng(42)
  for _ in range(10):
   x=rng.standard_normal(self.l.r);self.assertTrue(np.allclose(a.normal(x),b.normal(x),rtol=1e-12,atol=1e-12))
  z=integer_candidate(self.l,self.y,kernel='native');self.assertTrue(np.array_equal(z,integer_candidate(self.l,self.y)))
 @unittest.skipUnless(os.environ.get('PURPLE_KRYLOV_LIB'),'explicit local kernel build required')
 def test_native_actual_source_exact(self):
  r=Reader(self.g,Policy(()),'pcg',kernel='native');self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertEqual(r.kstats['exact'],1);self.assertEqual(r.stats['rank_pin_verified'],1);self.assertEqual(r.pool.accounting()['common']['entries'],0);self.assertLessEqual(r.pool.accounting()['charged'],TOTAL)
 def test_low_limit_refuses_without_fallback(self):
  r=Reader(self.g,Policy(()),'pcg',limit=1,fallback=False);self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)));self.assertGreater(r.stats['candidate_refused'],0)
 def test_low_limit_exact_same_m_fallback(self):
  r=Reader(self.g,Policy(()),'pcg',limit=1,fallback=True);self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertGreater(r.stats['fallback_calls'],0);self.assertGreater(r.stats['fallback_work_peak'],0);self.assertEqual(r.stats['source_proof_reads'],len(self.ks))
 def test_corrupted_lattice_refuses(self):
  y=self.y.copy();y[0]+=1
  with self.assertRaises(ValueError):integer_candidate(self.l,y)
 def test_rank_proof_current_and_singular_control(self):
  self.assertFalse(full_rank_mod(np.array([[1,1],[1,1]],dtype=np.int64),PRIMES[0]));z=audit_current(self.x,set());self.assertGreater(z['new'],0);self.assertTrue(all(x['prime']in PRIMES for x in z['rows']))
 def test_missing_page_pin_no_numeric_fallback(self):
  r=Reader(self.g,Policy(()),'pcg');pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.stats.get('fallback_calls',0),0)
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_selected_full_exact_control(self):
  r=Reader(self.g,Policy(()),'selected_full');self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertGreater(r.stats['selected_full_exact'],0)
 def test_rank_pin_stales_even_identical_M(self):
  r=Reader(self.g,Policy(()),'pcg');q=RankPin(self.p0,self.p0.seal,self.x.epoch,self.x.generation,self.x.source_seal,self.meta.signature);self.assertTrue(q.current(self.x,self.l));weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertFalse(q.current(self.x,self.l));self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base)
 def test_pending_exact_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=Reader(a.gate,Policy(()),'pcg');old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_exact_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,Policy(()),'pcg');self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
 def test_foreign_rank_pin_refuses_solve(self):
  r=Reader(self.g,Policy(()),'pcg');s=Solve(r,self.x,self.p0,self.meta,'pcg',96);s.pin=RankPin(self.p0,self.p0.seal,self.x.epoch,self.x.generation,self.x.source_seal,'foreign');
  with self.assertRaises(ValueError):s.solve(self.l,self.y,(0,),self.g.cache.pairs)
 def test_external_replaced_cache_no_source_bypass(self):
  from ..purple_integer_residual_jan01.decoder import IntegerCache
  r=Reader(self.g,Policy(()),'pcg');self.g.cache=IntegerCache(TOTAL,96<<10);self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  with self.assertRaises(ValueError):r.before_source()
  self.assertTrue(r.pool.retired)
 def test_known_work_cap(self):
  with self.assertRaises(ValueError):integer_candidate(self.l,self.y,work=1024)
if __name__=='__main__':unittest.main()
