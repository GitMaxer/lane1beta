import unittest
import numpy as np
from skew_role_operator_v33 import *
class Test(unittest.TestCase):
 def test_exact_rotation_and_inverse(self):
  reg=Registry(tuple('R%d'%i for i in range(128)),512);s=OperatorChart(reg);self.assertEqual(geometry_check(s.fixed),dict(skew_error=0.,orthogonal_error=0.,square_error=0.));a=np.stack([reg.identity(x)for x in reg._ids]);h=np.stack([s.direction(x,'sender','fixed')for x in reg._ids]);self.assertLess(np.max(np.abs(a@a.T-h@h.T)),1e-12)
  for ref in reg._ids:
   x=reg.identity(ref)
   for role in ROLES:
    h=s.direction(ref,role,'fixed');self.assertLess(np.max(np.abs(s.unbind_internal(h,role,'fixed')-x)),1e-12)
 def test_polar_preserves_geometry_and_budget(self):
  rng=np.random.default_rng(42);a=np.stack([unit(x)for x in rng.normal(size=(4,64))]);d=np.stack([project(x,y)for x,y in zip(rng.normal(size=(4,64)),a)]);j=base_operator();k,r=polar_skew(j,a,d);self.assertLessEqual(r['perturbation_rank'],8);self.assertTrue(all(v<1e-10 for v in geometry_check(k).values()));self.assertGreaterEqual(r['min_singular'],.5)
 def test_unknown_exact_and_matched_transport(self):
  s=OperatorChart(Registry(('A','B','C','D')));q=np.ones(64,dtype=np.float32)/8;y,m=s.transport(q,'unknown','sender','active');self.assertEqual(y.tobytes(),q.tobytes());self.assertEqual(m['angle'],0.)
  for role in ROLES:
   y,m=s.transport(q,'A',role,'fixed');self.assertAlmostEqual(m['angle'],.35,places=6);self.assertAlmostEqual(m['norm_ratio'],1,places=6)
 def test_source_disjoint_required(self):
  reg=Registry(tuple('R%d'%i for i in range(4)));a=OperatorChart(reg);rs=[]
  for ref in reg._ids:
   for role in ROLES:
    raw=f'{ref}-{role}'.encode();q=unit(np.random.default_rng(int.from_bytes(raw,'little')%2**32).normal(size=64)).astype('<f4');rs.append(Observation(ref,role,sha(raw),sha(raw),'fit',0,q.tobytes()))
  from dataclasses import replace
  with self.assertRaises((ValueError,RuntimeError)):a.fit(rs,[replace(x,split='cal')for x in rs])
  self.assertIsNone(a.qualification)
if __name__=='__main__':unittest.main()
