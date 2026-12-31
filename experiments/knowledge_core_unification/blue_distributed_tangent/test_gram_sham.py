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
    def test_unequal_norm_cue_directions_and_overflow(self):
        cues=np.stack((np.eye(64)[0],1e-11*np.eye(64)[1]))
        rot,rank,dim=compile_sham(cues,10341)
        self.assertEqual((rank,dim),(2,62))
        dirs=cues/np.linalg.norm(cues,axis=1,keepdims=True)
        np.testing.assert_allclose(dirs@rot.T,dirs,atol=1e-10,rtol=0.)
        with self.assertRaises(ValueError):compile_sham(np.full((1,64),1e308),1)
    def test_full_rank_panel_abstains(self):
        self.assertIsNone(compile_sham(np.eye(64),1))
if __name__=="__main__":unittest.main()
