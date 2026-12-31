import unittest
import numpy as np
from .semantic_geometry_alignment import fit_alignment,unit_rows,neighbors
class TestAlignment(unittest.TestCase):
    def test_numeric_fit(self):
        g=np.random.default_rng(42);x=unit_rows(g.normal(size=(64,8)));w=g.normal(size=(8,12));y=unit_rows(x@w);c=unit_rows(g.normal(size=(16,8)));d=unit_rows(c@w)
        X,Y,W,k,m=fit_alignment(x,y,c,d);self.assertGreater(m['cal'][m['ridge']]['cosine'],.8);self.assertEqual(neighbors(X,Y,c,k).shape,d.shape)
