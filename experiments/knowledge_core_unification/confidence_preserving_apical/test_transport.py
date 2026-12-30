import unittest,numpy as np
from transport import transport,confidence
class Tests(unittest.TestCase):
 def setUp(self):self.u=np.eye(64,dtype=np.float32)[0];self.v=np.eye(64,dtype=np.float32)[1]
 def test_flat_zero_and_singleton_exact(self):
  for s in ([0.,0.],[1.],[np.nan,1.]):
   for mode in ('source_residual','sham','opposite','amplitude_replacement','stock_replacement'):
    self.assertEqual(transport(self.u,self.v,s,mode=mode).vector.tobytes(),self.u.tobytes())
  self.assertEqual(transport(np.zeros(64,np.float32),self.v,[1.,0.]).vector.tobytes(),np.zeros(64,np.float32).tobytes())
 def test_continuity_at_flat_stock_discontinuity_control(self):
  a=transport(self.u,self.v,[0.,1e-5]);b=transport(self.u,self.v,[0.,1e-5],mode='stock_replacement');self.assertLess(a.actual_angle,1e-8);self.assertGreater(b.actual_angle,1.5)
 def test_matched_angle_and_norm(self):
  rng=np.random.default_rng(4331)
  for i in range(32):
   a=rng.normal(size=64).astype(np.float32);b=rng.normal(size=64).astype(np.float32);s=rng.normal(size=9);ys=[transport(a,b,s,mode=m)for m in ('source_residual','sham','opposite')]
   self.assertLess(max(y.actual_angle for y in ys)-min(y.actual_angle for y in ys),2e-7)
   self.assertTrue(all(abs(np.linalg.norm(y.vector.astype(float))-np.linalg.norm(a.astype(float)))<1e-6 for y in ys));self.assertTrue(all(not y.execution_permitted for y in ys));self.assertLessEqual(max(y.nominal_angle for y in ys),.35)
   u=a.astype(float)/np.linalg.norm(a.astype(float));q=[y.vector.astype(float)/np.linalg.norm(y.vector.astype(float)) for y in ys];t=[z-(z@u)*u for z in q];self.assertLess(abs(t[0]@t[1]),1e-7);self.assertLess(np.linalg.norm(t[0]+t[2]),1e-7)
 def test_antipode_source_fallback(self):self.assertEqual(transport(self.u,-self.u,[1.,0.]).vector.tobytes(),self.u.tobytes())
 def test_confidence_shift_and_permutation_invariance(self):
  x=np.array([.1,.2,.3]);self.assertAlmostEqual(confidence(x),confidence(x+4),places=14);self.assertAlmostEqual(confidence(x),confidence(x[::-1]),places=14)
 def test_bounded_input_validation_and_readonly(self):
  with self.assertRaises(ValueError):transport(self.u,self.v,[1.,0.],cap=1.)
  with self.assertRaises(ValueError):transport(self.u[:63],self.v,[1.,0.])
  y=transport(self.u,self.v,[1.,0.]);self.assertFalse(y.vector.flags.writeable)
