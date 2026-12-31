import unittest
from ..hkb.bound_world import HOME
from .partial_consensus import fit_partial
from .partial_world import calibration,held
from .lazy_policy import LazyPolicyMemory

class LazyPolicyTests(unittest.TestCase):
    def test_partial_mask_cost_crossover(self):
        r=fit_partial(calibration(10289),HOME,"sense");self.assertIsNotNone(r.chart)
        b,_,_=held(10289,128);a=LazyPolicyMemory.acquire(b,("sense",),(r.chart,),residual_limit=1)
        self.assertEqual(a.decision.selected,"full")
        b,_,_=held(10289,1024);a=LazyPolicyMemory.acquire(b,("sense",),(r.chart,),residual_limit=1)
        self.assertEqual(a.decision.selected,"lazy")
        self.assertLess(a.decision.lazy_with_basis_bytes,a.decision.full_bytes)
if __name__=="__main__":unittest.main()
