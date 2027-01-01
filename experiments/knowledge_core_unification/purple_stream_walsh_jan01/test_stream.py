import os,unittest
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy as MPolicy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Q,IntegerCache
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_packed_factor_jan01.factor import pack
from ..purple_packed_factor_jan01.audit import verify,witness
from ..purple_native_gram_jan01.kernel import full_native
from ..purple_incremental_factor_jan01.factor import full
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_adaptive_precision_jan01.cache import Policy,TOTAL,WORK
from .kernel import Kernel
from .inverse import Candidate,Checked
from .read import StaticReader,AdaptiveReader
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted local native candidates')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  o,cls.f,cls.p,cls.r=make(26511,96,'unstructured',48);a=Body.open(o,MPolicy(('sense',),26511,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.pages=sorted(self.x.pages,key=lambda p:-cheap_meta(p,self.g.policy,tuple(s.key for s in p.slots)).r);self.p0=self.pages[0];self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.y=spectrum(self.p0,self.l);self.rawy=self.y.astype(float)/(Q*np.sqrt(self.l.width));self.k=Kernel(self.l)
 def test_integer_forward_adjoint_exact_random_extremes(self):
  rng=np.random.default_rng(42);l=self.l;k=self.k
  for x in (np.zeros(l.r,dtype=np.int64),np.full(l.r,Q,dtype=np.int64),np.full(l.r,-Q,dtype=np.int64),rng.integers(-Q,Q+1,l.r,dtype=np.int64)):
   self.assertTrue(np.array_equal(k.forward(x),l.forward_int(x)))
  for y in (self.y,np.full(l.width,4*l.n*Q,dtype=np.int64),np.full(l.width,-4*l.n*Q,dtype=np.int64),rng.integers(-4*l.n*Q,4*l.n*Q+1,l.width,dtype=np.int64)):
   self.assertTrue(np.array_equal(k.adjoint(y),l.adjoint_int(y)))
 def test_wrong_input_bound_and_shape(self):
  with self.assertRaises(ValueError):self.k.forward(np.full(self.l.r,Q+1,dtype=np.int64))
  with self.assertRaises(ValueError):self.k.adjoint(np.full(self.l.width,4*self.l.n*Q+1,dtype=np.int64))
  with self.assertRaises(ValueError):self.k.forward(np.zeros(self.l.r,dtype=np.float64))
  with self.assertRaises(ValueError):self.k.adjoint(np.zeros(self.l.width-1,dtype=np.int64))
 def test_malformed_native_columns_reject(self):
  c=self.k.col.copy();c[1]=c[0];self.k.col=c
  with self.assertRaises(ValueError):self.k.forward(np.zeros(self.l.r,dtype=np.int64))
  self.k.col[1]=self.l.width
  with self.assertRaises(ValueError):self.k.adjoint(self.y)
 def test_static_native_exact_proof(self):
  r=StaticReader(self.g,32);self.assertEqual(r.read_batch(self.x,self.ks),self.base);s=r.pool.common.stats;self.assertGreater(s['stream_exact'],0);self.assertEqual(s['stream_independent_proofs'],s['stream_exact']);self.assertGreater(s['stream_adjoint_calls'],0);self.assertEqual(s.get('stream_python_fallback',0),0);self.assertLessEqual(r.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_missing_native_kernel_falls_back_python(self):
  r=StaticReader(self.g,64)
  with patch('experiments.knowledge_core_unification.purple_stream_walsh_jan01.inverse.Kernel',side_effect=ValueError('backend absent')):self.assertEqual(r.read_batch(self.x,self.ks),self.base)
  self.assertGreater(r.pool.common.stats['stream_python_fallback'],0);self.assertEqual(r.pool.common.stats.get('stream_exact',0),0)
 def test_faulty_native_residual_claim_not_authority(self):
  r=StaticReader(self.g,64);G,_=full_native(self.l);f,b=full(self.l,G);z=pack(f,b,G,64);r.pool.begin()
  # Deliberately fake candidate adjoint zero, forward lies exact. Independent
  # original Python forward must reject, then ordinary Python exact recovery.
  try:
   with patch('experiments.knowledge_core_unification.purple_stream_walsh_jan01.kernel.Kernel.adjoint',return_value=np.zeros(self.l.r,dtype=np.int64)),patch('experiments.knowledge_core_unification.purple_stream_walsh_jan01.kernel.Kernel.forward',return_value=self.y):
    self.assertTrue(np.array_equal(np.rint((Checked(z,r.pool.common)@self.rawy)*Q).astype(np.int64),np.rint((__import__('experiments.knowledge_core_unification.purple_integer_residual_jan01.decoder',fromlist=['Inverse']).Inverse(f,IntegerCache(0,0))@self.rawy)*Q).astype(np.int64)))
   self.assertEqual(r.pool.common.stats['stream_python_fallback'],1);self.assertEqual(r.pool.common.stats.get('stream_exact',0),0)
  finally:r.pool.end()
 def test_corrupt_real_lattice_no_wrong_accept(self):
  r=StaticReader(self.g,32);G,_=full_native(self.l);f,b=full(self.l,G);z=pack(f,b,G,32);y=self.y.copy();y[0]+=1;r.pool.begin()
  try:
   with self.assertRaises(ValueError):Checked(z,r.pool.common)@(y.astype(float)/(Q*np.sqrt(self.l.width)))
  finally:r.pool.end()
 def test_transition_and_history_exact(self):
  r=AdaptiveReader(self.g,Policy('tier',8,8));base={p.slots[0].key:self.x.read_batch((p.slots[0].key,))for p in ()} # no raw cache bypass after attachment
  for _ in range(10):self.assertEqual(r.read_batch(self.x,self.ks),self.base)
  self.assertEqual(r.pool.common.stats['stream_exact'],10);self.assertLessEqual(r.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_real_source_write_exact_and_stale(self):
  r=StaticReader(self.g,32);self.assertEqual(r.read_batch(self.x,self.ks),self.base);ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:self.a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(r.read_batch(self.x,self.ks),tuple(('stale_or_pending',None)for _ in self.ks))
 def test_exact_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=StaticReader(a.gate,64);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.ks),tuple(('stale_or_pending',None)for _ in self.ks))
if __name__=='__main__':unittest.main()
