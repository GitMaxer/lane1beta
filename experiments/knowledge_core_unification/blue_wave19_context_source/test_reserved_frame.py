"""Off-manifold inverse must refuse rather than infer arbitrary typed facts."""
import unittest
import numpy as np
from . import reserved_frame as reserve
from .fixture import design,source_fixture
from .factor_frame import features,NAMES

class ReserveInverseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  seed=11303;rows,source,_,_=design(seed);owner,C,_,_=source_fixture(seed+17000)
  assert owner.digest()==source.owner.digest()
  visible=tuple(tuple(r['visible']) for r in rows if r['split']=='train')
  initial=reserve.fit(source,visible,seed)
  cls.source=source;cls.expanded=reserve.acquire(source,initial,tuple(c[0]for c in C),seed)
  cls.v=cls.expanded.witnesses[0][0];status,cls.x=reserve.encode(source,cls.expanded,cls.v)
  assert status=='encoded'
 def test_valid_and_wrong_carrier(self):
  got=reserve.inverse(self.source,self.expanded,self.x)
  for n,t in zip(NAMES,features(self.source,self.v)):np.testing.assert_allclose(got[n],t,atol=1e-9,rtol=0)
  initial=self.expanded.initial
  E=np.concatenate([np.asarray(b.embedding)for b in initial.base.frame.blocks]+[np.asarray(initial.base.radii).T,np.asarray(initial.radial)[:,None]]+[np.asarray(g.embedding)for g in self.expanded.grown],axis=1)
  u=np.random.default_rng(42).normal(size=64);u-=E@(E.T@u);u/=np.linalg.norm(u)
  self.assertRaises(ValueError,reserve.inverse,self.source,self.expanded,u)
 def test_negative_radius_and_wrong_block_energy(self):
  initial=self.expanded.initial;u=np.asarray(initial.radial);bad=self.x-2*u*(u@self.x)
  self.assertRaises(ValueError,reserve.inverse,self.source,self.expanded,bad)
  self.assertRaises(ValueError,reserve.inverse,self.source,self.expanded,u)

if __name__=='__main__':unittest.main()
