import unittest
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .modular import mod_inverse,signed_crt,condition,PRIMES,MODULUS,Q
from .read import SelectiveReader,selected_decode
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,cls.f,cls.p,cls.r=make(25431,24,'unstructured',12);a=Body.open(b,Policy(('sense',),25431,'geo',True,lattice_bits=40),1<<20,cache_budget=224<<10,pair_budget=64<<10);cls.raw=export(a)
 def setUp(self):self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:len(p.slots));self.keys=(self.p0.slots[0].key,)
 def reader(self,mode='dual',fallback=False):return SelectiveReader(self.g,224<<10,mode,fallback=fallback)
 def test_exact_crt(self):
  x=np.array([-Q,-1,0,1,Q],dtype=np.int64);self.assertGreater(MODULUS,2*Q);self.assertTrue(np.array_equal(signed_crt(x%PRIMES[0],x%PRIMES[1]),x))
  z=np.array([Q+1],dtype=np.int64)
  with self.assertRaises(ValueError):signed_crt(z%PRIMES[0],z%PRIMES[1])
 def test_singular_modulus(self):
  p=PRIMES[0];G=np.array([[p,0],[0,1]],dtype=np.int64)
  with self.assertRaises(ValueError):mod_inverse(G,p)
 def test_ill_conditioned(self):
  with self.assertRaises(ValueError):condition(np.array([[1,0],[0,10**12]],dtype=np.int64),256)
 def test_both_exact_selected(self):
  keys=tuple(s.key for s in self.p0.slots[:3]);base=self.x.read_batch(keys)
  for mode in ('adjoint','dual'):
   r=self.reader(mode);self.assertEqual(r.read_batch(self.x,keys),base);self.assertEqual(r.read_batch(self.x,keys),base);self.assertLessEqual(r.accounting()['selective']['bytes'],224<<10)
 def test_missing_page_pin_refuses(self):
  r=self.reader(fallback=True);pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertEqual(r.read_batch(self.x,self.keys),(('interference',None),));self.assertEqual(r.stats['auth_refused'],1);self.assertEqual(r.stats['full_fallback'],0)
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_forged_page_payload(self):
  p=replace(self.p0,payload=self.p0.payload+b'\x00');r=self.reader()
  with self.assertRaises(ValueError):selected_decode(p,self.x.memory.policy,self.x.memory.templates,self.keys,r.cache,self.g.cache.pairs)
 def test_stale_source_update(self):
  r=self.reader();old=self.x;weak=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');self.a.write(weak);self.assertGreater(self.g.issued.epoch,old.epoch);self.assertEqual(self.g.issued.generation,old.generation);self.assertEqual(r.read_batch(old,self.keys),(('stale_or_pending',None),));self.assertEqual(r.read_batch(self.g.issued,self.keys),self.g.issued.read_batch(self.keys))
 def test_pending_refusal(self):
  owner=type(self.a.owner).loads(self.a.owner.dumps());a=Body.open(owner,self.g.policy,self.g.allocation()['combined'],cache_budget=224<<10,pair_budget=64<<10,share_metadata=True);r=SelectiveReader(a.gate,224<<10,'adjoint');old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');self.assertEqual(a.write(ops).status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.keys),(('stale_or_pending',None),))
 def test_full_numeric_fallback_only(self):
  # Unstructured actual page has residuals, forced tiny selective workspace
  # refuses modular decode. Actual current full integer fallback only.
  r=self.reader('adjoint',True);r.cache.work=1;base=self.x.read_batch(self.keys);self.assertEqual(r.read_batch(self.x,self.keys),base);self.assertGreater(r.stats['full_fallback'],0);z=self.reader('adjoint',False);z.cache.work=1;self.assertEqual(z.read_batch(self.x,self.keys),(('interference',None),))
 def test_dual_cache_corruption_rebuild(self):
  r=self.reader('dual');base=self.x.read_batch(self.keys);self.assertEqual(r.read_batch(self.x,self.keys),base);k,d=next(iter(r.cache.duals.items()));r.cache.duals[k]=replace(d,pin=b'0'*32);self.assertEqual(r.read_batch(self.x,self.keys),base);self.assertGreater(r.cache.stats['dual_invalid'],0)
 def test_no_proposal_competitor_omission(self):
  w=list(self.f)[2];q=Request((Route(self.p[w],'sense','agent','patient',self.f[w]),),top_k=1);raw=self.a.propose_batch((q,)).frames[0].wire();r=self.reader();r.read_batch(self.x,self.keys);self.assertFalse(hasattr(r,'propose'));self.assertEqual(self.a.propose_batch((q,)).frames[0].wire(),raw)
