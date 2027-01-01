import os,unittest
from collections import Counter
import numpy as np
from ..hkb.lattice import Field
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,canonical
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_pooled_geometry_jan01.read import cheap_meta
from .proof import canonical_rows,match_vector,proof,Q
from .read import GeoProof,FlatProof
TOTAL=448<<10
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.raw={}
  for carrier in ('flat','geo'):
   o,cls.f,cls.p,cls.r=make(26911,48,'correlated',24);a=Body.open(o,Policy(('sense',),26911,carrier,True,lattice_bits=40),4<<20,cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0,share_metadata=True);cls.raw[carrier]=export(a)
 def setUp(self):
  self.a=restore(self.raw['geo'],h(self.raw['geo']));self.g=self.a.gate;self.x=self.g.issued;self.p0=max(self.x.pages,key=lambda p:cheap_meta(p,self.g.policy,()).r);self.keys=tuple(s.key for s in self.p0.slots);self.base=self.x.read_batch(self.keys)
 def test_random_source_canonical_exact(self):
  rng=np.random.default_rng(42);counts=Counter()
  for _ in range(64):
   p=rng.random((64,3));p/=p.sum(axis=1)[:,None];rows=tuple((i,i%64,tuple(v))for i,v in enumerate(p));a=canonical_rows(rows,self.g.policy,counts);b=tuple((i,l,canonical(v,self.g.policy))for i,l,v in rows);self.assertEqual(a,b)
  self.assertGreater(counts['proof_vector_rows'],3000);self.assertGreater(counts['proof_scalar_rows'],0)
 def test_ambiguous_rounding_boundaries_scalar(self):
  rows=[];rng=np.random.default_rng(43)
  for _ in range(20):
   k=int(rng.integers(1,Q//4));a=(k+.5)/Q
   for v in (np.nextafter(a,0.),a,np.nextafter(a,1.)):
    b=.5;rows.append((len(rows),1,(float(v),b,float(1-v-b))))
  z=tuple(rows);counts=Counter();self.assertEqual(canonical_rows(z,self.g.policy,counts),tuple((i,l,canonical(v,self.g.policy))for i,l,v in z));self.assertEqual(counts['proof_scalar_rows'],len(rows))
 def test_extreme_and_subnormals(self):
  ps=[(0.,0.,1.),(1.,0.,0.),(.5,.5,0.),(1/3,1/3,1/3),(np.nextafter(0.,1.),0.,1.),(np.nextafter(1.,0.),np.nextafter(0.,1.),0.)];rows=tuple((i,1,p)for i,p in enumerate(ps));self.assertEqual(canonical_rows(rows,self.g.policy,Counter()),tuple((i,l,canonical(v,self.g.policy))for i,l,v in rows))
 def test_invalid_simplex_refusal(self):
  for p in ((np.nan,0.,1.),(-.1,.5,.6),(.2,.3,.4)):
   with self.assertRaises(ValueError):canonical_rows(((0,1,p),),self.g.policy,Counter())
 def test_one_grid_difference_rejected_despite_tolerance(self):
  src=Field(((0,1,(.5,.25,.25)),));f=Field(((0,1,(.5+1/Q,.25-1/Q,.25)),));self.assertFalse(match_vector(f,src,self.g.policy,Counter()));self.assertTrue(match_vector(src,src,self.g.policy,Counter()))
 def test_wrong_ordinal_refused(self):
  src=Field(((0,1,(.5,.25,.25)),));f=Field(((0,2,(.5,.25,.25)),));self.assertFalse(match_vector(f,src,self.g.policy,Counter()))
 def test_actual_proof_same_receipt_and_source(self):
  fs=self.p0.decode(self.g.policy,self.x.memory.templates,self.g.cache);s=self.p0.slots[0];a=proof(self.x,s,fs[s.key],Counter(),'ordinary');b=proof(self.x,s,fs[s.key],Counter(),'vector');self.assertEqual(a,b)
 def test_actual_proof_wrong_field_refused(self):
  fs=self.p0.decode(self.g.policy,self.x.memory.templates,self.g.cache);s=self.p0.slots[0];f=fs[s.key];rows=list(f.rows);i,l,v=rows[0];rows[0]=(i,(l+1)%64,v)
  with self.assertRaises(ValueError):proof(self.x,s,Field(tuple(rows)),Counter(),'vector')
 def test_actual_geo_flat_source_exact(self):
  r=GeoProof(self.g,32);self.assertEqual(r.read_batch(self.x,self.keys),self.base);self.assertGreater(r.stats['proof_vector_rows'],0);self.assertLessEqual(r.pool.accounting()['actual_aux_heap'],TOTAL)
  a=restore(self.raw['flat'],h(self.raw['flat']));x=a.gate.issued;keys=tuple(x.memory._index);f=x.read_batch(keys);r=FlatProof(a.gate);self.assertEqual(r.read_batch(x,keys),f);self.assertGreater(r.stats['proof_vector_rows'],0)
 def test_actual_complete_pins_refuse_missing(self):
  r=GeoProof(self.g,32);pin=self.g._page_pins.pop(id(self.p0))
  try:self.assertTrue(all(s in ('interference','stale_or_pending')for s,_ in r.read_batch(self.x,self.keys)))
  finally:self.g._page_pins[id(self.p0)]=pin
 def test_actual_source_change_stale(self):
  r=GeoProof(self.g,32);self.assertEqual(r.read_batch(self.x,self.keys),self.base);ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:self.a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(r.read_batch(self.x,self.keys),tuple(('stale_or_pending',None)for _ in self.keys));self.assertEqual(r.read_batch(self.g.issued,self.keys),self.base)
 def test_actual_pending_cap(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.g.policy,self.g.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=GeoProof(a.gate,64);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,self.keys),tuple(('stale_or_pending',None)for _ in self.keys))
if __name__=='__main__':unittest.main()
