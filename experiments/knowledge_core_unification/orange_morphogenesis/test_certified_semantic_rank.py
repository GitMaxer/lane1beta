import unittest
import numpy as np
from .adaptive_semantic_width import scores,winner
from .certified_semantic_rank import PreparedSemanticBank
class TestCertifiedRank(unittest.TestCase):
    def test_exact_random_tied_and_negative(self):
        g=np.random.default_rng(42)
        for width in (256,1024,4096):
            C=g.normal(size=(64,width));bank=PreparedSemanticBank(C,block=min(512,width))
            for q in (g.normal(size=width),C[1],-C[2]):self.assertEqual(bank.rank(q)['winner'],winner(scores(q,C))[0])
        C=np.ones((4,256));q=np.ones(256);self.assertIsNone(PreparedSemanticBank(C,block=64).rank(q)['winner'])
        with self.assertRaises(ValueError):PreparedSemanticBank(np.zeros((2,256)))
