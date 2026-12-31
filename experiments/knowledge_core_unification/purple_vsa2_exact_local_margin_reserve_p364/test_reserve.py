import unittest
from dataclasses import replace
import numpy as np
from .reserve import FullReserveView,full_dense_bound,full_sparse_bound,apply_bound
class Tests(unittest.TestCase):
    def test_conflict_clips(self):
        s=[2.,0.,1.];view=FullReserveView.issue(s,0,.5)
        self.assertEqual(view.bound(1,0,1.,2.,expected=view.sha),.5)
    def test_zero_overlap(self):
        view=FullReserveView.issue([2.,0.,1.],0,.5)
        self.assertEqual(view.bound(1,0,0.,2.,expected=view.sha),2.)
    def test_top3_competitors_changed(self):
        s=np.array([5.,4.,3.,2.,1.]);view=FullReserveView.issue(s,0,.5)
        self.assertEqual(view.bound(1,2,-1.,2.,expected=view.sha),full_dense_bound(s,0,.5,1,2,-1.,2.))
    def test_invalid_prior_margin(self):
        with self.assertRaises(ValueError):FullReserveView.issue([1.,2.],0,0.)
    def test_modified_snapshot(self):
        view=FullReserveView.issue([2.,0.,1.],0,.5)
        with self.assertRaises(ValueError):replace(view,top3=(1,2)).bound(1,0,0.,2.,expected=view.sha)
    def test_stale(self):
        view=FullReserveView.issue([2.,0.,1.],0,.5)
        with self.assertRaises(ValueError):view.bound(1,0,0.,2.,expected="stale")
if __name__=="__main__":unittest.main()
