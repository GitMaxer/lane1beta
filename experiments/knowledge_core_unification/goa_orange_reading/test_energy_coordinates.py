import unittest
import numpy as np
from .residual_screen import ResidualScreenSession,pack_residual,pair_upper
from .fixtures import make_bank,activation,records
from .reading import _cos
from ziwago.memory.native_knowledge_core import Event,HarmonicCode

class EnergyCoordinatesTests(unittest.TestCase):
 def test_source_only_exact_coordinate_budget_and_conservation(self):
  b,rng=make_bank(n=96,zones=8);c=b.pages[0].code;a=activation(b,c);s=ResidualScreenSession(b,max_prepared_bytes=1000000);p=tuple(s.prepare_role(i,c,a,packing='slab',storage='fp32') for i in range(3));bank_pin=b.fingerprint()
  for m in (8,16,32):
   fixed=s.prepare_residual(c,a,coordinates=m);energy=s.prepare_residual(c,a,coordinates=m,selection_policy='energy')
   self.assertEqual(fixed.logical_bytes,energy.logical_bytes);self.assertEqual(fixed.build_source_bytes,energy.build_source_bytes)
   for x,y in zip(fixed.blocks,energy.blocks):
    matrix=np.stack([page.payload[b.layout.slices[y.pair+3]] for page in energy.pages]).astype(np.float64);e=np.einsum('ij,ij->j',matrix,matrix)
    expected=sorted(map(int,np.argsort(-e,kind='stable')[:m]));self.assertEqual(y.coords.tolist(),expected)
    self.assertGreaterEqual(e[y.coords].sum()+1e-10,e[x.coords].sum())
    self.assertEqual(y.index_bytes,2*y.width);self.assertFalse(y.coords.flags.writeable);self.assertFalse(y.remaining.flags.writeable)
    self.assertEqual(set(y.coords)|set(y.remaining),set(range(y.width)));self.assertFalse(set(y.coords)&set(y.remaining))
   expected=energy.logical_bytes;small=ResidualScreenSession(b,max_prepared_bytes=expected-1)
   with self.assertRaises(MemoryError):small.prepare_residual(c,a,coordinates=m,selection_policy='energy')
   for k in range(8):
    q=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v))for v in b.pages[k].code.fields]);qa=activation(b,q,1+k);sel=qa.zones[::2]
    self.assertIs(s.prepare_residual(q,activation(b,q),coordinates=m,selection_policy='energy'),energy)
    for t,limit in ((-.2,1),(.2,2),(.8,None)):
     d=s.read(q,qa,zones=sel,threshold=t,limit=limit)
     for r in (fixed,energy):
      z=s.read_residual_C(p,r,q,qa,zones=sel,threshold=t,limit=limit);self.assertEqual(records(z.receipt),records(d));self.assertIs(s.qualify_result(z.receipt,activation=qa),z.receipt)
      self.assertEqual(z.stats.query_gather_bytes,z.stats.query_index_bytes*2)
   self.assertEqual(b.fingerprint(),bank_pin)
  self.assertTrue(b.learn(a,Event(c.fingerprint,1000,a.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.read_residual_C(p,energy,c,a)
 def test_varying_nonprefix_coordinates_and_energy_ties(self):
  rng=np.random.default_rng(59)
  comparisons=0
  for d in (32,64,128,256):
   p=rng.normal(size=(64,d)).astype(np.float32);p[:32,:d//2]*=1e-6;p[32:,d//2:]*=1e-6
   for m in (4,8,d//2):
    for k in range(8):
     coords=tuple(sorted(map(int,rng.choice(d,m,replace=False))))
     x=pack_residual(0,p,coords)
     for q in (rng.normal(size=d).astype(np.float32),p[k],-p[k],np.zeros(d,np.float32)):
      u,_,_,_=pair_upper(x,q);exact=np.array([_cos(q,v,np.linalg.norm(q))for v in p]);self.assertTrue(np.all(exact<=u+1e-14));comparisons+=len(p)
  self.assertEqual(comparisons,24576)
