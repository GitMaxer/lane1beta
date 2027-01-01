import os,unittest
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_krylov_residual_jan01.solver import integer_candidate
from ..purple_krylov_residual_jan01.read import RankPin
from ..purple_krylov_residual_jan01.rank_audit import audit_current
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .fused import candidate,FusedStage,VARIANTS,TOTAL_ITER
from .read import Reader,Policy,Solve,TOTAL
@unittest.skipUnless(os.environ.get('PURPLE_FUSED_LIB'),'explicit local fused kernel required')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25931,32,'unstructured',16);a=Body.open(b,MPolicy(('sense',),25931,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);self.meta=cheap_meta(self.p0,self.g.policy,self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.l=Layout.from_slots(shape(self.p0.slots,bits),self.p0.width,self.g.policy.seed);self.y=spectrum(self.p0,self.l)
 def test_all_variants_exact_and_iteration_bound(self):
  ref=integer_candidate(self.l,self.y)
  for v in VARIANTS:
   stats=Counter();x=candidate(self.l,self.y,v,stats=stats);self.assertTrue(np.array_equal(ref,x));self.assertTrue(np.array_equal(self.l.forward_int(x),self.y));self.assertLessEqual(stats['iterations'],TOTAL_ITER);self.assertEqual(stats['iterations'],stats['iter32']+stats['iter64']);self.assertEqual(stats['exact'],1)
 def test_precision_work_buffers(self):
  a=FusedStage(self.l,32);b=FusedStage(self.l,64);self.assertLess(a.resident_arrays(),b.resident_arrays());self.assertEqual(a.scratch.dtype,np.float32);self.assertEqual(b.scratch.dtype,np.float64)
 def test_mixed_exact_defect_not_approximate(self):
  stats=Counter();x=candidate(self.l,self.y,'mixed2',stats=stats);self.assertGreater(stats['iter32'],0);self.assertGreater(stats['restarts'],0);self.assertTrue(np.array_equal(self.l.forward_int(x),self.y));self.assertEqual(stats['exact'],1)
 def test_low_cumulative_limit_refusal_accounted(self):
  stats=Counter()
  with self.assertRaises(ValueError):candidate(self.l,self.y,'mixed1',stats=stats,total_limit=1)
  self.assertEqual(stats['iterations'],1);self.assertEqual(stats['refused'],1);self.assertEqual(stats['exact'],0)
 def test_malformed_spectrum_no_exact_accept(self):
  y=self.y.copy();y[0]+=1
  with self.assertRaises(ValueError):candidate(self.l,y,'mixed2')
 def test_actual_mixed_source_and_rank(self):
  r=Reader(self.g,Policy(()),'mixed2');self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertEqual(r.kstats['exact'],1);self.assertEqual(r.stats['rank_pin_verified'],1);self.assertLessEqual(r.pool.accounting()['charged'],TOTAL);self.assertGreater(audit_current(self.x,set())['new'],0)
 def test_explicit_same_m_fallback(self):
  r=Reader(self.g,Policy(()),'mixed1',limit=1);self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertGreater(r.stats['fallback_calls'],0);self.assertGreater(r.stats['fallback_work_peak'],0);self.assertEqual(r.kstats['iterations'],1)
 def test_no_fallback_refusal(self):
  r=Reader(self.g,Policy(()),'mixed1',limit=1,fallback=False);self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)));self.assertGreater(r.stats['candidate_refused'],0)
 def test_foreign_rank_pin_refuses_solve(self):
  r=Reader(self.g,Policy(()),'mixed1');s=Solve(r,self.x,self.p0,self.meta,'mixed1',TOTAL_ITER);s.pin=RankPin(self.p0,self.p0.seal,self.x.epoch,self.x.generation,self.x.source_seal,'foreign')
  with self.assertRaises(ValueError):s.solve(self.l,self.y,(0,),self.g.cache.pairs)
 def test_missing_page_pin_no_fallback(self):
  r=Reader(self.g,Policy(()),'mixed2');pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.stats.get('fallback_calls',0),0)
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_same_m_source_epoch_and_pending(self):
  r=Reader(self.g,Policy(()),'mixed1');weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base)
 def test_exact_cap_pending(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=Reader(a.gate,Policy(()),'mixed2');old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_exact_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,Policy(()),'fused64');self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
 def test_replaced_cache_no_source_bypass(self):
  from ..purple_integer_residual_jan01.decoder import IntegerCache
  r=Reader(self.g,Policy(()),'mixed1');self.g.cache=IntegerCache(TOTAL,96<<10);self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  with self.assertRaises(ValueError):r.before_source()
  self.assertTrue(r.pool.retired)
 def test_known_work_cap(self):
  with self.assertRaises(ValueError):candidate(self.l,self.y,'mixed1',work=1024)
if __name__=='__main__':unittest.main()
