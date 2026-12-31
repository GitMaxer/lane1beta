import unittest,numpy as np
from .local_alpha_contrast import fit_alpha,transfer
class TestLocalAlpha(unittest.TestCase):
    def test_bounds_no_label_and_drift(self):
        rng=np.random.default_rng(321);a=np.ones((8,7));b=np.clip(.5+rng.normal(0,.01,(20,8,7)),0,None);r=np.clip(b+rng.normal(0,.04,b.shape),0,None);c=np.clip(.5+rng.normal(0,.01,(12,8,7)),0,None);d=np.clip(c+rng.normal(0,.04,c.shape),0,None)
        for mode in ('principal','permuted','diverse'):
            z,info=fit_alpha(a,b,r,c,d,mode=mode);self.assertEqual(z.shape,a.shape);self.assertTrue(np.all((z>=.1)&(z<=2.5)));self.assertLessEqual(info['cal_baseline_drift'],info['cal_drift_limit']+1e-15);self.assertGreaterEqual(info['cal_signal'],info['cal_baseline_signal']-1e-15);self.assertTrue(np.array_equal(a,np.ones_like(a)))
        with self.assertRaises(ValueError):fit_alpha(a,b,r,c,d,max_drift=.5)
