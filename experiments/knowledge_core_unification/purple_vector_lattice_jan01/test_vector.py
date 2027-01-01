import os,unittest,zlib
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,Page,LATTICE,lattice_pack,lattice_unpack,canonical
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_pooled_geometry_jan01.read import cheap_meta
from .decode import words,exact_grid,decode,checked
from .read import Geo,Flat,TOTAL
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  o,cls.f,cls.p,cls.r=make(26711,96,'unstructured',48);a=Body.open(o,Policy(('sense',),26711,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);cls.raw=export(a);o,*_=make(26711,96,'unstructured',48);a=Body.open(o,Policy(('sense',),26711,'flat',True,lattice_bits=40),4<<20,cache_budget=0,pair_budget=0,share_metadata=True);cls.flat=export(a)
 def setUp(self):
  self.a=restore(self.raw,h(self.raw));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:cheap_meta(p,self.g.policy,()).r);self.keys=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.keys)
 def test_all_word_sizes_signed_extrema_raw_and_zip(self):
  rng=np.random.default_rng(42)
  for size in range(1,9):
   lo=-(1<<(size*8-1));hi=(1<<(size*8-1))-1;vals=[lo,hi,-1,0,1]+[int(rng.integers(-2**30,2**30))%max(1,hi) for _ in range(23)];raw=b''.join(int(v).to_bytes(size,'little',signed=True)for v in vals);sh=np.frombuffer(raw,np.uint8).reshape(-1,size).T.copy().tobytes()
   for mode,p in ((0,raw),(1,zlib.compress(sh,9))):self.assertTrue(np.array_equal(words(bytes((size,mode))+p,len(vals)),np.array(vals,dtype=np.int64)))
 def test_malformed_payload_bounded_refusal(self):
  for payload in (b'',b'\x00\x00',b'\x09\x00',b'\x01\x02',b'\x02\x00x',b'\x01\x01'+zlib.compress(b'xx'),b'\x01\x01'+zlib.compress(b'x')+b'x'):
   with self.assertRaises((ValueError,zlib.error)):words(payload,1)
 def test_exact_grid_template_reject_off_grid_or_simplex(self):
  self.assertTrue(np.array_equal(exact_grid((.5,.25,.25)),np.array([Q//2,Q//4,Q//4],dtype=np.int64)))
  for v in ((1/3,1/3,1/3),(-1/Q,1.,1/Q),(.5,.4,.1),(.5,.25,.5)):
   with self.assertRaises(ValueError):exact_grid(v)
 def test_all_actual_geo_pages_vector_ordinary_exact(self):
  for p in self.x.pages:
   s=Counter();ordinary=p.decode(self.g.policy,self.x.memory.templates,self.g.cache);v=decode(p,self.g.policy,self.x.memory.templates,self.g.cache,s);self.assertEqual(v,ordinary);self.assertEqual(s['vector_exact_pages'],1)
 def test_all_actual_flat_pages_vector_ordinary_exact(self):
  a=restore(self.flat,h(self.flat));x=a.gate.issued
  for p in x.pages:
   s=Counter();self.assertEqual(decode(p,a.gate.policy,x.memory.templates,a.gate.cache,s),p.decode(a.gate.policy,x.memory.templates,a.gate.cache));self.assertEqual(s['vector_exact_pages'],1)
 def test_vector_and_ordinary_adapter_exact_actual_source(self):
  r=Geo(self.g,32);self.assertEqual(r.read_batch(self.x,self.keys),self.base);self.assertGreater(r.stats['vector_exact_pages'],0);self.assertEqual(r.stats.get('vector_refused',0),0);self.assertEqual(r.stats['source_proofs'],len(self.keys));self.assertLessEqual(r.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_flat_same_optimization_actual_source(self):
  a=restore(self.flat,h(self.flat));x=a.gate.issued;ks=tuple(x.memory._index);ref=x.read_batch(ks);r=Flat(a.gate);self.assertEqual(r.read_batch(x,ks),ref);self.assertGreater(r.stats['vector_exact_pages'],0);self.assertEqual(r.stats['source_proofs'],len(ks))
 def test_explicit_incompatible_candidate_fallback_and_source(self):
  r=Geo(self.g,32)
  with patch('experiments.knowledge_core_unification.purple_vector_lattice_jan01.decode.exact_grid',side_effect=ValueError('not full dyadic template')):self.assertEqual(r.read_batch(self.x,self.keys),self.base)
  self.assertEqual(r.stats['vector_fallback_pages'],1)
 def test_missing_and_duplicate_no_hidden_competitor(self):
  r=Geo(self.g,64);unknown=tuple(['foreign']*len(self.keys[0]));ks=(self.keys[0],unknown,self.keys[0]);self.assertEqual(r.read_batch(self.x,ks),(self.base[0],('missing',None),self.base[0]));self.assertEqual(r.stats['source_proofs'],1)
 def test_actual_payload_tamper_fails_before_vector(self):
  r=Geo(self.g,32);old=self.p0.payload
  try:
   object.__setattr__(self.p0,'payload',bytes(len(old)));self.assertTrue(all(s in ('stale_or_pending','interference')for s,_ in r.read_batch(self.x,self.keys)));self.assertEqual(r.stats.get('vector_exact_pages',0),0)
  finally:object.__setattr__(self.p0,'payload',old)
 def test_actual_source_change_stale_and_new_exact(self):
  r=Geo(self.g,32);self.assertEqual(r.read_batch(self.x,self.keys),self.base);ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:self.a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(r.read_batch(self.x,self.keys),tuple(('stale_or_pending',None)for _ in self.keys));self.assertEqual(r.read_batch(self.g.issued,self.keys),self.base)
 def test_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=Geo(a.gate,64);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.keys),tuple(('stale_or_pending',None)for _ in self.keys))
if __name__=='__main__':unittest.main()
