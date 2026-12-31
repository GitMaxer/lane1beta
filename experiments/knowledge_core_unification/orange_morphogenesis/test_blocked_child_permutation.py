import unittest,numpy as np
from .blocked_child_permutation import qualify
class TestBlockedPermutation(unittest.TestCase):
    def test_singleton_blocks_cannot_establish_null(self):
        x=np.tile(np.eye(2),(8,1));q=np.tile(np.eye(2),(4,1))
        m,ch,opts,p,n=qualify(x,x,q,q,np.arange(len(x)),7)
        self.assertIsNone(ch);self.assertEqual(p,1.);self.assertEqual(n,0)
    def test_grounded_pairs_vs_blocked_null(self):
        x=np.tile(np.eye(2),(8,1));q=np.tile(np.eye(2),(4,1))
        m,ch,opts,p,n=qualify(x,x,q,q,np.repeat(np.arange(8),2),58)
        self.assertIsNotNone(ch);self.assertLessEqual(p,.05);self.assertGreaterEqual(n,16)
