import unittest
import numpy as np
from ziwago.scco.representation_alignment import fit_alignment,functional_sources

class TestRepresentationAlignment(unittest.TestCase):
    def test_mean_and_moments(self):
        x=np.array([[0.,2.],[2.,4.],[4.,6.]])
        y=x+np.array([3.,-1.])
        for mode in ('mean','moments','paired'):
            a=fit_alignment(x,y,mode=mode)
            np.testing.assert_allclose(a.transform(x),y,atol=1e-12)
            self.assertFalse(a.scale.flags.writeable)
    def test_paired_residual(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(40,4));y=x[:,::-1]+2
        a=fit_alignment(x,y,mode='paired',ridge=.01)
        t=rng.normal(size=(20,4));np.testing.assert_allclose(a.transform(t),t[:,::-1]+2,atol=.01)
        b=fit_alignment(x,y[::-1],mode='paired',ridge=.01)
        self.assertGreater(np.mean((b.transform(t)-(t[:,::-1]+2))**2),.1)
    def test_selection(self):
        y=np.tile([0,1],10);x=np.zeros((20,3,8));x[:,0,2]=y;x[:,1,5]=1-y
        self.assertEqual(functional_sources(x,y,2,2),(2,5))
    def test_invalid(self):
        for x,y in [([[float('nan')]],[[1.]]),([[1.,2.]],[[1.]])]:
            with self.assertRaises(ValueError):fit_alignment(x,y)
        with self.assertRaises(ValueError):fit_alignment([[1.]],[[1.],[2.]],mode='paired')
        with self.assertRaises(ValueError):functional_sources(np.zeros((4,2,4)),np.zeros(4),2,2)
