import os,unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,Q
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_incremental_factor_jan01.factor import full,overlap
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_derived_gram_jan01.gram import issue,reconstruct
from ..purple_derived_gram_jan01.audit import witness,verify
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .kernel import Kernel,full_native,derived_native,SENTINEL
from .read import Reader,TOTAL
@unittest.skipUnless(os.environ.get('PURPLE_GRAM_LIB'),'explicit local exact native Gram kernel')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(26231,32,'unstructured',16);a=Body.open(b,Policy(('sense',),26231,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.G=self.l.gram(PairCache(0));self.f0,self.b0=full(self.l,self.G);self.z0=issue(self.f0,self.b0,self.G)
 def edited(self,swap=False):
  s=list(self.ss);j=next(i for i,v in enumerate(s)if v.mask.bit_count()>2);v=s[j];mask=v.mask^(1<<v.indices()[1]);
  if swap:mask|=1<<next(i for i in range(64)if not(v.mask>>i&1))
  s[j]=replace(v,mask=mask);return Layout.from_slots(tuple(s),self.l.width,self.l.seed)
 def test_exact_native_full_python_parity(self):
  G,info=full_native(self.l);self.assertEqual(G.dtype,np.int64);self.assertTrue(np.array_equal(G,self.G));self.assertEqual(info['changed_words'],self.l.r**2)
 def test_native_both_widths_exact(self):
  for w in(256,512):
   if self.l.r<=w:
    l=Layout.from_slots(self.ss,w,self.l.seed);G,_=full_native(l);self.assertTrue(np.array_equal(G,l.gram(PairCache(0))))
 def test_native_changed_rows_exact(self):
  n=self.edited(True);G,info=derived_native(self.f0,self.b0,self.z0,n,overlap(self.l,n));self.assertTrue(np.array_equal(G,n.gram(PairCache(0))));self.assertEqual(info['reused_words']+info['changed_words'],n.r**2);self.assertGreater(info['pair_calls'],0)
 def test_native_delete_no_cross(self):
  n=self.edited();G,info=derived_native(self.f0,self.b0,self.z0,n,overlap(self.l,n));self.assertTrue(np.array_equal(G,n.gram(PairCache(0))));self.assertEqual(info['changed_words'],0);self.assertEqual(info['pair_calls'],0)
 def test_invalid_sign_and_column_refusal(self):
  k=Kernel(self.l);G=np.full((self.l.r,self.l.r),SENTINEL,dtype=np.int64);mask=np.ones(self.l.r,dtype=np.uint8);k.signs[0,0]=127
  with self.assertRaises(ValueError):k.fill(G,mask)
  k=Kernel(self.l);k.a[0]=self.l.width
  with self.assertRaises(ValueError):k.fill(G,mask)
 def test_incomplete_changed_rows_no_sentinel_admission(self):
  k=Kernel(self.l);G=np.full((self.l.r,self.l.r),SENTINEL,dtype=np.int64);mask=np.zeros(self.l.r,dtype=np.uint8);mask[0]=1
  with self.assertRaises(ValueError):k.fill(G,mask)
 def test_bad_mask_refused(self):
  k=Kernel(self.l);G=np.zeros((self.l.r,self.l.r),dtype=np.int64);mask=np.ones(self.l.r,dtype=np.uint8);mask[0]=2
  with self.assertRaises(ValueError):k.fill(G,mask)
 def test_native_factor_exact_integer_forward(self):
  G,_=full_native(self.l);f,b=full(self.l,G);x=np.random.default_rng(42).integers(-Q//4,Q//4,size=self.l.r,dtype=np.int64);y=self.l.forward_int(x);r=Reader(self.g,'native_full');r.pool.begin()
  try:z=Inverse(f,r.pool.common)@(y.astype(float)/(Q*np.sqrt(self.l.width)));self.assertTrue(np.array_equal(np.rint(z*Q).astype(np.int64),x))
  finally:r.pool.end()
 def test_strict_independent_audit_detects_wrong_native(self):
  r=Reader(self.g,'native_full',strict_audit=True);orig=full_native
  def fake(l):
   G,info=orig(l);G[0,1]+=1;G[1,0]+=1;return G,info
  with patch('experiments.knowledge_core_unification.purple_native_gram_jan01.cache.full_native',fake):self.assertEqual(r.read_batch(self.x,self.ks),self.base)
  self.assertGreater(r.pool.common.stats['strict_mismatch'],0);self.assertGreater(r.pool.common.stats['python_full_fallback'],0)
 def test_explicit_native_unavailable_fallback(self):
  r=Reader(self.g,'native_full')
  with patch('experiments.knowledge_core_unification.purple_native_gram_jan01.cache.full_native',side_effect=ValueError('backend absent')):self.assertEqual(r.read_batch(self.x,self.ks),self.base)
  self.assertGreater(r.pool.common.stats['python_full_fallback'],0)
 def test_actual_native_source_strict_observer(self):
  o,f,p,rr=make(26203,48,'correlated',24);a=Body.open(o,Policy(('sense',),26203,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Reader(a.gate,'native_derived',strict_audit=True);records=[];r.pool.common.observer=lambda ss,l,z,backend:records.append(witness(ss,l,z))
  for name,k,ops in schedule(f,p,rr)[:4]:
   x=a.gate.issued;pg=x.pages[x.memory._index[k]];r.read_batch(x,tuple(s.key for s in pg.slots));v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_and_memory_current');self.assertFalse(x.current());self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(a.gate.issued,(k,))))
  c=r.pool.common;self.assertGreater(c.stats['derive_success'],0);self.assertEqual(c.stats['strict_mismatch'],0);self.assertEqual(verify(records)['verified'],c.stats['native_issued']);self.assertLessEqual(r.pool.accounting()['charged'],TOTAL)
 def test_bad_prior_digest_native_full_fallback(self):
  o,f,p,rr=make(26203,48,'correlated',24);a=Body.open(o,Policy(('sense',),26203,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Reader(a.gate,'native_derived');name,k,ops=schedule(f,p,rr)[0];x=a.gate.issued;pg=x.pages[x.memory._index[k]];ks=tuple(v.key for v in pg.slots);r.read_batch(x,ks);sig=cheap_meta(pg,a.gate.policy,ks).signature;c=r.pool.common;old=c.entries[sig];bd=c.bounds[sig];G=reconstruct(old,bd,c.grams[sig]);G[0,1]+=1;G[1,0]+=1;c.grams[sig]=issue(old,bd,G);v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_and_memory_current');self.assertGreater(c.stats['derive_refused'],0);self.assertGreater(c.stats['derive_full_fallback'],0);self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(a.gate.issued,(k,))))
 def test_same_m_epoch_stale(self):
  r=Reader(self.g,'native_full');weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base)
 def test_exact_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=Reader(a.gate,'native_full');old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,'native_full');self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
 def test_missing_page_pin_no_numeric_read(self):
  r=Reader(self.g,'native_full');pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  finally:self.g._page_pins[id(self.p0)]=pin
if __name__=='__main__':unittest.main()
