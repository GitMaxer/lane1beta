import os,unittest
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,IntegerCache,Q
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_native_gram_jan01.kernel import full_native
from ..purple_incremental_factor_jan01.factor import full
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .factor import pack
from .inverse import Candidate,Checked
from .audit import witness,verify
from .read import Reader,TOTAL
@unittest.skipUnless(os.environ.get('PURPLE_GRAM_LIB')and os.environ.get('PURPLE_PACKED_LIB'),'explicit local exact Gram and packed triangular kernels')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(26331,32,'unstructured',16);a=Body.open(b,Policy(('sense',),26331,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.G,_=full_native(self.l);self.f0,self.b0=full(self.l,self.G);self.y=spectrum(self.p0,self.l);self.rawy=self.y.astype(float)/(Q*np.sqrt(self.l.width))
 def test_exact_fp32_fp64_lattice_and_half_lower(self):
  ref=Inverse(self.f0,IntegerCache(0,0))@self.rawy;zs={k:pack(self.f0,self.b0,self.G,k)for k in(32,64)};self.assertEqual(2*len(zs[32].lower),len(zs[64].lower));self.assertGreater(zs[32].quant_res,0)
  for k,z in zs.items():
   s=Counter();out=Candidate(z,SimpleNamespace(stats=s))@self.rawy;self.assertTrue(np.array_equal(ref,out));self.assertTrue(np.array_equal(self.l.forward_int(np.rint(out*Q).astype(np.int64)),self.y));self.assertEqual(s['verified_integer'],1)
   if k==32:self.assertGreater(s['defect_steps'],0)
 def test_independent_quantized_factor_witness(self):
  z=pack(self.f0,self.b0,self.G,32);res=verify([witness(z,'build')]);self.assertEqual(res['verified'],1)
 def test_tampered_packed_pin_refuses(self):
  z=pack(self.f0,self.b0,self.G,32);bad=replace(z,lower=bytes(len(z.lower)));self.assertFalse(bad.intact())
  with self.assertRaises(ValueError):Candidate(bad,SimpleNamespace(stats=Counter()))@self.rawy
 def test_forged_candidate_exact_proof_full_fallback(self):
  z=pack(self.f0,self.b0,self.G,32);bad=replace(z,lower=(np.frombuffer(z.lower,'<f4')*2).astype('<f4').tobytes());bad=replace(bad,pin=bad.seal());r=Reader(self.g,32);r.pool.begin()
  try:out=Checked(bad,r.pool.common)@self.rawy;self.assertTrue(np.array_equal(self.l.forward_int(np.rint(out*Q).astype(np.int64)),self.y));self.assertEqual(r.pool.common.stats['fp64_fallback'],1);self.assertEqual(r.pool.common.entries[self.l.signature].precision,64)
  finally:r.pool.end()
 def test_explicit_native_packed_unavailable_fallback(self):
  r=Reader(self.g,32)
  with patch('experiments.knowledge_core_unification.purple_packed_factor_jan01.inverse.solve',side_effect=ValueError('backend absent')):self.assertEqual(r.read_batch(self.x,self.ks),self.base)
  self.assertGreater(r.pool.common.stats['fp64_fallback'],0)
 def test_pair_reserve_factorial_same_actual_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,1<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);r0=Reader(a.gate,32);r96=Reader(self.g,32);self.assertEqual(r0.pool.common.factor_budget-r96.pool.common.factor_budget,96<<10);self.assertEqual(r0.pool.total,r96.pool.total);self.assertEqual(r0.read_batch(a.gate.issued,self.ks),self.base);self.assertLessEqual(r0.pool.accounting()['charged'],TOTAL)
 def test_actual_fp32_source_and_independent_witness(self):
  r=Reader(self.g,32);records=[];r.pool.common.observer=lambda z,k:records.append(witness(z,k));self.assertEqual(r.read_batch(self.x,self.ks),self.base);weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base);self.assertEqual(verify(records)['verified'],len(records));self.assertLessEqual(r.pool.accounting()['charged'],TOTAL)
 def test_actual_fp64_control(self):
  r=Reader(self.g,64);self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertGreater(r.pool.common.stats['fp64_exact'],0);self.assertEqual(r.pool.common.stats['fp32_exact'],0)
 def test_missing_page_pin_no_numeric_read(self):
  r=Reader(self.g,32);pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_exact_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=Reader(a.gate,32);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,32);self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
 def test_actual_replaced_cache_no_source_bypass(self):
  r=Reader(self.g,32);self.g.cache=IntegerCache(TOTAL,96<<10);self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  with self.assertRaises(ValueError):r.before_source()
 def test_corrupted_lattice_no_approximate_acceptance(self):
  z=pack(self.f0,self.b0,self.G,32);y=self.y.copy();y[0]+=1
  with self.assertRaises(ValueError):Candidate(z,SimpleNamespace(stats=Counter()))@(y.astype(float)/(Q*np.sqrt(self.l.width)))
if __name__=='__main__':unittest.main()
