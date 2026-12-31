import unittest
import numpy as np
from .gram_sham import compile_sham,panel
class GramShamTests(unittest.TestCase):
    def test_entire_multi_cue_gram_preserved(self):
        for seed in (10337,10339):
            rng=np.random.default_rng(seed);cues=rng.normal(size=(8,64));cues/=np.linalg.norm(cues,axis=1)[:,None]
            codes=rng.normal(size=(12,64));codes/=np.linalg.norm(codes,axis=1)[:,None]
            p=panel(cues,codes,seed)
            self.assertLess(p["isometric"]["gram_error"],1e-10)
            self.assertLess(p["isometric"]["norm_error"],1e-10)
            self.assertGreater(p["isometric"]["mean_direction_change"],.1)
            self.assertGreater(p["permutation"]["gram_error"],1e-4)
    def test_full_rank_panel_abstains(self):
        self.assertIsNone(compile_sham(np.eye(64),1))
if __name__=="__main__":unittest.main()
