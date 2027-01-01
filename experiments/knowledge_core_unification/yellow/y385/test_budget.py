import unittest,numpy as np
from .budget import fence,possible
class Test(unittest.TestCase):
 def test_exact_construct(self):
  for seed in range(32):
   r=np.random.default_rng(seed);g=r.normal(0,3,128);k=r.uniform(.03,1,128);e=r.random(128)>.1;desired=e&(g>0)
   v,rec=fence(g,k,e,desired)
   self.assertEqual(float(v.sum()),192);np.testing.assert_array_equal(e&(g+k*(v-1.5)>0),desired)
 def test_immutable_and_refractory(self):
  g=np.ones(128)*-10;e=np.ones(128,bool);s=np.zeros(128,bool);s[0]=True
  self.assertIsNone(fence(g,np.ones(128),e,s));can_on,can_off=possible(g,e);self.assertFalse(can_on.any());self.assertTrue(can_off.all())
  e[0]=False;self.assertIsNone(fence(np.zeros(128),np.ones(128),e,s))
 def test_mass_can_make_pattern_infeasible(self):
  # All eligible cells need >5 current, so per-cell feasible but total impossible.
  g=np.full(128,-3.5);self.assertIsNone(fence(g,np.ones(128),np.ones(128,bool),np.ones(128,bool)))
if __name__=='__main__':unittest.main()
