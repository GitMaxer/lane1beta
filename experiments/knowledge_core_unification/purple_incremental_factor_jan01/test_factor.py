import unittest
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,Q
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_krylov_residual_jan01.rank_audit import full_rank_mod,PRIMES
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .factor import full,incremental,overlap,unpack,seal_factor
from .cache import CheckedInverse,TOTAL
from .read import Reader
from .world import schedule
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(26031,32,'unstructured',16);a=Body.open(b,Policy(('sense',),26031,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.G=self.l.gram(PairCache(0));self.f0,self.b0=full(self.l,self.G)
 def smaller(self):
  s=list(self.ss);j=next(i for i,v in enumerate(s)if v.mask.bit_count()>2);v=s[j];mask=v.mask^(1<<v.indices()[1]);s[j]=replace(v,mask=mask);return Layout.from_slots(tuple(s),self.l.width,self.l.seed)
 def test_exact_delete_and_append_canonical(self):
  n=self.smaller();G=n.gram(PairCache(0));m=overlap(self.l,n);self.assertIsNotNone(m);f,b,info=incremental(self.f0,self.b0,n,G,m);self.assertEqual(info['removed'],2);self.assertTrue(b.valid(f));self.assertTrue(full_rank_mod(G,PRIMES[0]));self.assertTrue(np.allclose(unpack(f)@unpack(f).T,G/n.width,atol=1e-10));f2,b2,z=incremental(f,b,self.l,self.G,overlap(n,self.l));self.assertEqual(z['added'],2);self.assertGreater(z['swaps'],0);self.assertTrue(b2.valid(f2));self.assertTrue(np.allclose(unpack(f2)@unpack(f2).T,self.G/self.l.width,atol=1e-10))
 def test_updated_factor_integer_forward(self):
  n=self.smaller();G=n.gram(PairCache(0));f,b,_=incremental(self.f0,self.b0,n,G,overlap(self.l,n));x=np.random.default_rng(42).integers(-Q//4,Q//4,size=n.r,dtype=np.int64);y=n.forward_int(x);r=Reader(self.g,True);raw=y.astype(float)/(Q*np.sqrt(n.width));r.pool.begin()
  try:z=Inverse(f,r.pool.common)@raw;self.assertTrue(np.array_equal(np.rint(z*Q).astype(np.int64),x))
  finally:r.pool.end()
 def test_foreign_sign_identity_refuses(self):
  n=self.smaller();bad=replace(n,sign_bits=bytes([n.sign_bits[0]^1])+n.sign_bits[1:]);self.assertIsNone(overlap(self.l,bad))
 def test_tampered_old_bound_refuses(self):
  n=self.smaller();G=n.gram(PairCache(0));bad=replace(self.b0,low=self.b0.low*.9);self.assertFalse(bad.valid(self.f0))
  with self.assertRaises(ValueError):incremental(self.f0,bad,n,G,overlap(self.l,n))
 def test_exact_gram_malformed_refuses(self):
  n=self.smaller();G=n.gram(PairCache(0));G[0,1]+=1
  with self.assertRaises(ValueError):incremental(self.f0,self.b0,n,G,overlap(self.l,n))
 def test_forged_numeric_factor_exact_proof_fallback(self):
  L=unpack(self.f0)*2.;f,b=seal_factor(self.l,L,self.b0.low,self.b0.high,'incremental');r=Reader(self.g,True);y=spectrum(self.p0,self.l);raw=y.astype(float)/(Q*np.sqrt(self.l.width));r.pool.begin()
  try:z=CheckedInverse(f,b,r.pool.common)@raw;self.assertTrue(np.array_equal(self.l.forward_int(np.rint(z*Q).astype(np.int64)),y));self.assertEqual(r.pool.common.stats['proof_fallback'],1)
  finally:r.pool.end()
 def test_actual_source_mask_delete_restore(self):
  # Development actual source world known to exercise small structural edits.
  o,f,p,rr=make(26017,128,'unstructured',64);a=Body.open(o,Policy(('sense',),26017,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Reader(a.gate,True)
  for name,k,ops in schedule(f,p,rr)[:2]:
   x=a.gate.issued;page=x.pages[x.memory._index[k]];self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(x,tuple(v.key for v in page.slots))));v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_and_memory_current');self.assertFalse(x.current());self.assertEqual(r.read_batch(x,(k,)),(('stale_or_pending',None),));self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(a.gate.issued,(k,))))
  self.assertGreaterEqual(r.pool.common.stats['incremental_success'],2);self.assertGreater(r.pool.common.stats['removed'],0);self.assertGreater(r.pool.common.stats['added'],0);self.assertLessEqual(r.pool.accounting()['charged'],TOTAL)
 def test_full_control_exact(self):
  r=Reader(self.g,False);self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertEqual(r.pool.common.stats['incremental_attempts'],0)
 def test_overcharge_not_undercount(self):
  r=Reader(self.g,True);r.read_batch(self.x,self.ks);m=r.gate.cache.entries;k=next(iter(m));r.pool.begin()
  try:m.charges[k]+=128;m.payload+=128;r.pool.deep_audit();m.charges[k]=0;m.payload=sum(m.charges.values());
  finally:r.pool.opened=False
  r.pool.retire('test explicit independent audit')
  with self.assertRaises(ValueError):r.pool.requalify()
 def test_missing_page_pin_no_numeric_read(self):
  r=Reader(self.g,True);pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_same_m_epoch_stale(self):
  r=Reader(self.g,True);weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base)
 def test_pending_exact_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=Reader(a.gate,True);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,True);self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
if __name__=='__main__':unittest.main()
