import unittest
import numpy as np
from .observability import bounds
class TestObservability(unittest.TestCase):
    def test_exact_collision(self):
        x=np.array([[0.],[-0.],[1.]])
        y=np.array([[0.],[2.],[3.]])
        b=bounds(x,y)
        self.assertEqual(b['unique'],2)
        self.assertEqual(b['exact_conflicting_pairs'],1)
        self.assertAlmostEqual(b['exact_collision_mse_lower_bound'],2/3)
        self.assertTrue(np.signbit(x[1,0]))
    def test_lipschitz_envelope(self):
        r=np.random.default_rng(38);x=r.normal(size=(16,4));y=4*x
        b=bounds(x,y)
        self.assertEqual(b['lower_bounds'][3]['L'],4.)
        self.assertAlmostEqual(b['lower_bounds'][3]['mse_lower_bound'],0.)
        # A concrete admissible predictor cannot beat the certificate.
        for item in b['lower_bounds']:
            L=item['L'];prediction=min(4.,L)*x
            self.assertLessEqual(item['mse_lower_bound'],float(np.mean((prediction-y)**2))+1e-12)
    def test_two_case_sharp(self):
        x=np.array([[0.],[1.]])
        y=np.array([[0.],[3.]])
        b=bounds(x,y,(1.,))
        self.assertAlmostEqual(b['lower_bounds'][0]['mse_lower_bound'],1.)
if __name__=='__main__':unittest.main()
