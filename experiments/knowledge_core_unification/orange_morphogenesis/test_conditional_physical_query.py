import unittest,numpy as np
from .conditional_physical_query import fit_conditional
class TestConditionalQuery(unittest.TestCase):
    def test_redundant_features_devalued(self):
        r=np.random.default_rng(137);y=np.repeat(np.arange(2),200);a=y+r.normal(0,.5,len(y));x=np.c_[a,a,y+r.normal(0,.5,len(y))]
        m=fit_conditional(x,y,2,(0,1,2),strength=2.)
        p0=np.array([.5,.5]);p,h=m.update(p0,(),0,1.);q,g=m.select(p,h)
        self.assertEqual(q,2)
        with self.assertRaises(ValueError):m.update(p,h,0,1.)
        pp,hh=m.update(p,h,q,1.);self.assertAlmostEqual(pp.sum(),1.);self.assertEqual(len(hh),2)
