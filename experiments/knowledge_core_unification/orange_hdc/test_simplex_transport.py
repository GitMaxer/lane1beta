import unittest,math
import numpy as np
from simplex_transport import Atlas
class Simplex(unittest.TestCase):
 def test_exact_common_input_and_refusal(self):
  a=Atlas(5,64,('a','b','c','d'));q=np.random.default_rng(42).standard_normal(64);q=q/np.linalg.norm(q);z=np.stack([a.transport(q,s)for s in a.sources]);want=math.cos(.35)**2-math.sin(.35)**2/3;np.testing.assert_allclose(z@z.T,np.eye(4)*(1-want)+want,atol=1e-12);np.testing.assert_allclose(z@q,math.cos(.35),atol=1e-12)
  with self.assertRaises(ValueError):a.transport(-a.anchor,'a')
  with self.assertRaises(ValueError):a.transport(q,'unknown')
  with self.assertRaises(ValueError):a.transport(np.zeros(64),'a')
  self.assertTrue(np.array_equal(a.transport(q,'a',True),a.transport(q,'b',True)))
