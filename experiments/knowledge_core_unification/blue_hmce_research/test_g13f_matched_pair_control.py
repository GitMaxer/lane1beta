import unittest
import numpy as np
import torch
from g13f_matched_pair_control import controls,read,ANGLE,TOL
class Tests(unittest.TestCase):
 def test_exact_matched_pair_not_semantic(self):
  g=np.random.default_rng(1671);m=g.normal(size=64).astype(np.float32);x=g.normal(size=64).astype(np.float32);y=g.normal(size=64).astype(np.float32);r=controls(m,x,y);self.assertEqual(r['swapped'],r['marker'][::-1]);self.assertNotEqual(r['orthogonal_pair'],r['marker']);self.assertEqual(r,controls(m,x,y));self.assertLess(abs(r['geometry']['marker']['pair_angle']-r['geometry']['orthogonal_pair']['pair_angle']),TOL)
 def test_degenerate_no_control(self):
  m=np.eye(64,dtype=np.float32)[0];x=np.eye(64,dtype=np.float32)[1]
  with self.assertRaises(RuntimeError):controls(m,m,x)
  with self.assertRaises(RuntimeError):controls(m,x,x)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
