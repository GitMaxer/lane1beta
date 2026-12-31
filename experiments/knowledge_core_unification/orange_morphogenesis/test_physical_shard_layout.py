import unittest,numpy as np
from .physical_shard_layout import score,allocate
class TestLayout(unittest.TestCase):
    def test_equal_unique_budget_and_match(self):
        r=np.random.default_rng(42);x=r.normal(size=(80,12));y=np.stack([x[:,:4],x[:,4:8],x[:,8:]])
        s=score(x,y);a=allocate(s);self.assertEqual(len(set(a.ravel())),12)
        for i in range(3):self.assertEqual(set(a[i]),set(range(4*i,4*(i+1))))
        self.assertEqual(allocate(s,overlap=True).shape,(3,4))
