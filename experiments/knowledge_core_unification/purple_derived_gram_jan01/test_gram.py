import os,unittest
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
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .gram import issue,reconstruct,derive
from .read import Reader,NativeControl,TOTAL
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(26131,32,'unstructured',16);a=Body.open(b,Policy(('sense',),26131,'geo',True,lattice_bits=40),1<<20,cache_budget=TOTAL,pair_budget=96<<10);cls.raw=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.ks=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.ks);_,_,bits=self.p0.metadata(self.g.policy);self.ss=shape(self.p0.slots,bits);self.l=Layout.from_slots(self.ss,self.p0.width,self.g.policy.seed);self.G=self.l.gram(PairCache(0));self.f0,self.b0=full(self.l,self.G);self.z0=issue(self.f0,self.b0,self.G)
 def edited(self,swap=False):
  s=list(self.ss);j=next(i for i,v in enumerate(s)if v.mask.bit_count()>2);v=s[j];mask=v.mask^(1<<v.indices()[1]);
  if swap:mask|=1<<next(i for i in range(64)if not(v.mask>>i&1))
  s[j]=replace(v,mask=mask);return Layout.from_slots(tuple(s),self.l.width,self.l.seed)
 def test_exact_reconstruct_digest(self):self.assertTrue(np.array_equal(reconstruct(self.f0,self.b0,self.z0),self.G))
 def test_derived_delete_restore_exact(self):
  n=self.edited();G,info=derive(self.f0,self.b0,self.z0,n,overlap(self.l,n),PairCache(0));self.assertTrue(np.array_equal(G,n.gram(PairCache(0))));self.assertEqual(info['changed_words'],0);self.assertEqual(info['pair_calls'],0);f,b=full(n,G);z=issue(f,b,G,'derived',self.z0.gram_sha);self.assertTrue(np.array_equal(reconstruct(f,b,z),G));G2,i=derive(f,b,z,self.l,overlap(n,self.l),PairCache(0));self.assertTrue(np.array_equal(G2,self.G));self.assertGreater(i['changed_words'],0);self.assertEqual(i['reused_words']+i['changed_words'],self.l.r**2)
 def test_mixed_remove_add_exact_cross(self):
  n=self.edited(True);G,info=derive(self.f0,self.b0,self.z0,n,overlap(self.l,n),PairCache(0));self.assertTrue(np.array_equal(G,n.gram(PairCache(0))));self.assertEqual(info['removed'],2);self.assertEqual(info['added'],2);self.assertEqual(info['reused_words']+info['changed_words'],n.r**2)
 def test_sealed_wrong_digest_reconstruction_refuses(self):
  G=self.G.copy();G[0,1]+=1;G[1,0]+=1;bad=issue(self.f0,self.b0,G);self.assertTrue(bad.valid(self.f0,self.b0))
  with self.assertRaises(ValueError):reconstruct(self.f0,self.b0,bad)
 def test_unsealed_proof_refuses(self):
  bad=replace(self.z0,gram_sha=bytes(32));self.assertFalse(bad.valid(self.f0,self.b0))
  with self.assertRaises(ValueError):reconstruct(self.f0,self.b0,bad)
 def test_sign_mismatch_no_reuse(self):
  n=self.edited();bad=replace(n,sign_bits=bytes([n.sign_bits[0]^1])+n.sign_bits[1:]);self.assertIsNone(overlap(self.l,bad))
 def test_derived_full_factor_exact_integer(self):
  n=self.edited(True);G,_=derive(self.f0,self.b0,self.z0,n,overlap(self.l,n),PairCache(0));f,b=full(n,G);x=np.random.default_rng(42).integers(-Q//4,Q//4,size=n.r,dtype=np.int64);y=n.forward_int(x);r=Reader(self.g,'derived_full');r.pool.begin()
  try:z=Inverse(f,r.pool.common)@(y.astype(float)/(Q*np.sqrt(n.width)));self.assertTrue(np.array_equal(np.rint(z*Q).astype(np.int64),x))
  finally:r.pool.end()
 def test_actual_derive_audit_on_mask_churn(self):
  o,f,p,rr=make(26101,64,'unstructured',32);a=Body.open(o,Policy(('sense',),26101,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Reader(a.gate,'derived_full',audit=True);records=[]
  from .audit import witness,verify
  r.pool.common.observer=lambda ss,l,z:records.append(witness(ss,l,z))
  for name,k,ops in schedule(f,p,rr)[:2]:
   x=a.gate.issued;page=x.pages[x.memory._index[k]];self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(x,tuple(v.key for v in page.slots))));v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_and_memory_current');self.assertFalse(x.current());self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(a.gate.issued,(k,))))
  c=r.pool.common;self.assertGreaterEqual(c.stats['derive_success'],2);self.assertEqual(c.stats['independent_audits'],c.stats['derive_success']);self.assertEqual(c.stats['independent_mismatch'],0);self.assertEqual(verify(records)['verified'],c.stats['derived_issued']);self.assertLessEqual(r.pool.accounting()['charged'],TOTAL);self.assertTrue(all(type(z.gram_sha)is bytes and len(z.gram_sha)==32 for z in c.grams.values()))
 def test_actual_digest_mismatch_falls_back_full(self):
  o,f,p,rr=make(26101,64,'unstructured',32);a=Body.open(o,Policy(('sense',),26101,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Reader(a.gate,'derived_full');name,k,ops=schedule(f,p,rr)[0];x=a.gate.issued;page=x.pages[x.memory._index[k]];ks=tuple(v.key for v in page.slots);r.read_batch(x,ks);sig=cheap_meta(page,a.gate.policy,ks).signature;c=r.pool.common;old=c.entries[sig];bound=c.bounds[sig];G=reconstruct(old,bound,c.grams[sig]);G[0,1]+=1;G[1,0]+=1;c.grams[sig]=issue(old,bound,G);v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_and_memory_current');self.assertGreater(c.stats['derive_refused'],0);self.assertGreater(c.stats['derive_full_fallback'],0);self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(a.gate.issued,(k,))))
 def test_full_control_exact(self):
  r=Reader(self.g,'full');self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertEqual(r.pool.common.stats['derive_attempts'],0)
 @unittest.skipUnless(os.environ.get('PURPLE_KRYLOV_LIB'),'explicit native control kernel')
 def test_native_control_same_source(self):
  r=NativeControl(self.g);self.assertEqual(r.read_batch(self.x,self.ks),self.base);self.assertGreater(r.kstats['exact'],0)
 def test_same_m_epoch_stale(self):
  r=Reader(self.g,'derived_full');weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');c=r.controlled(lambda:self.a.write(weak));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(self.x.generation,self.g.issued.generation);self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(self.x,self.ks)));self.assertEqual(r.read_batch(self.g.issued,self.ks),self.base)
 def test_exact_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=96<<10,share_metadata=True);r=Reader(a.gate,'derived_full');old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');v=r.controlled(lambda:a.write(ops));self.assertEqual(v.status,'source_committed_memory_pending');self.assertTrue(all(s=='stale_or_pending'for s,_ in r.read_batch(old,self.ks)))
 def test_exact_proposal_wire_unmodified(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);z=self.a.propose_batch((q,)).frames[0].wire();r=Reader(self.g,'derived_full');self.assertEqual(r.controlled(lambda:self.a.propose_batch((q,))).frames[0].wire(),z)
 def test_missing_page_pin_no_numeric_read(self):
  r=Reader(self.g,'derived_full');pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s=='interference'for s,_ in r.read_batch(self.x,self.ks)))
  finally:self.g._page_pins[id(self.p0)]=pin
if __name__=='__main__':unittest.main()
