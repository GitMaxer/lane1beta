import unittest
import numpy as np
from .normalize import scales,gain_scales,normalized,evaluate
from ..y270.identify import ANCHORS
class TestNormalize(unittest.TestCase):
    def fixture(self):
        r=np.random.default_rng(42);rows=[]
        for part,n in (('fit',12),('val',8),('gaincal',8),('held',8)):
            for i in range(n):
                q=r.normal(size=8);u=r.normal(size=4)
                for g in (ANCHORS if part in ('fit','val') else (.4,.5,.6,.7)[i%4:i%4+1]):
                    rows.append(dict(split=part,source=f'{part}:{i}',gain=g,z=np.stack([q*np.exp(g*j) for j in range(4)]),input=u))
        return rows
    def test_scale_has_no_fourth_target(self):
        f=[r for r in self.fixture() if r['split']=='fit'];s=scales(f)
        ff=[{**r,'z':r['z'].copy()} for r in f]
        for r in ff:r['z'][3]*=1e6
        np.testing.assert_array_equal(scales(ff),s)
        for g in ANCHORS:
            z=gain_scales(s,g);np.testing.assert_allclose(z[1:]/z[:-1],np.exp(g),atol=1e-12)
    def test_scale_only_predicts_geometric_fixture(self):
        a=evaluate(self.fixture());self.assertEqual(a['status'],'diagnostic')
        self.assertLess(a['results']['identity']['held']['rollout']['mse'],1e-20)
        self.assertLess(a['results']['candidate']['held']['rollout']['mse'],1e-20)
        self.assertLessEqual(max(a['results']['candidate']['normalized_anchor_norms']),1+1e-12)
    def test_shape_and_refusal(self):
        r=self.fixture();self.assertEqual(evaluate(r[:-1])['status'],'phase_refused')
if __name__=='__main__':unittest.main()
