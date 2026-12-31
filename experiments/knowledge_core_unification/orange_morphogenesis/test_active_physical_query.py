import unittest,numpy as np
from .active_physical_query import fit_measurements,entropy
class TestActiveQuery(unittest.TestCase):
    def test_select_information_not_noise(self):
        r=np.random.default_rng(134);y=np.repeat(np.arange(2),100);x=np.c_[y+r.normal(0,.01,200),r.normal(size=200)]
        m=fit_measurements(x,y,2,(0,1));q,g=m.select([.5,.5]);self.assertEqual(q,0);self.assertGreater(g,.2)
        p=m.update([.5,.5],q,1.);self.assertGreater(p[1],.9);self.assertLess(entropy(p),entropy([.5,.5]))
        self.assertEqual(m.select(p,(0,1)),None)
