import unittest
import numpy as np
from resonator import books, bind, factorize

class TestResonator(unittest.TestCase):
 def setUp(self):
  self.b=books(301,512,(4,4,4)); self.k=(0,2,1); self.q=bind(self.b,self.k)
 def test_known(self):
  r=factorize(self.b,self.q,support={self.k:('witness',)},seed=1)
  self.assertEqual(r.hypotheses[0].factors,self.k)
  self.assertEqual(r.hypotheses[0].support,('witness',))
  self.assertEqual(r.hypotheses[0].interpretation,"hypothesis")
 def test_revocation(self):
  r=factorize(self.b,self.q,support={},seed=1)
  self.assertEqual(r.hypotheses[0].support,())
  self.assertEqual(r.hypotheses[0].interpretation,"hypothesis")
 def test_ambiguity(self):
  k2=(2,0,3);q=self.q+bind(self.b,k2)
  r=factorize(self.b,q,seed=1)
  self.assertEqual(r.status,"ambiguous")
  self.assertEqual({x.factors for x in r.hypotheses[:2]},{self.k,k2})
 def test_empty(self):
  self.assertEqual(factorize(self.b,np.zeros(512)).status,'empty')
 def test_nonfinite(self):
  with self.assertRaises(ValueError): factorize(self.b,np.full(512,np.nan))
 def test_determinism(self):
  self.assertEqual(factorize(self.b,self.q,seed=3),factorize(self.b,self.q,seed=3))
 def test_bounded(self):
  r=factorize(self.b,self.q,starts=2,sweeps=6)
  self.assertLessEqual(r.steps,12)
  self.assertLessEqual(r.comparisons,12*12)

if __name__=='__main__': unittest.main()
