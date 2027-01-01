import unittest,numpy as np
from balanced_temporal_role import choose
class BalanceRole(unittest.TestCase):
 def test_determinism_balance_and_train_nonincrease(self):
    r=np.random.default_rng(1);x=r.random((128,64));x/=x.sum(axis=1,keepdims=True)
    a,b,p=choose(x,17301);u,v,q=choose(x,17301);self.assertTrue(np.array_equal(a,u)and np.array_equal(b,v));self.assertEqual(p,q);self.assertEqual(sum(b>0),32);self.assertLessEqual(np.max(abs(x@b)),np.max(abs(x@a))+1.e-12)
