import unittest
import numpy as np
from pair_geometry import make
from chart_consensus import models, run, spectral_consensus

class TestConsensus(unittest.TestCase):
    def test_inference_labels_not_used(self):
        x,i,j,r=make(33,'nonlinear')
        tr=(i<48)&((j-i)%8>=2)
        a,p=models(x,i,j,tr)
        ii=i.copy();jj=j.copy()
        ii[~tr]=-909;jj[~tr]=-444
        b,q=models(x,ii,jj,tr)
        np.testing.assert_array_equal(p,q)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
    def test_fitting_independent_of_test_inputs(self):
        x,i,j,r=make(33,'additive')
        tr=(i<48)&((j-i)%8>=2)
        a,p=models(x,i,j,tr)
        y=x.copy();y[~tr]+=500
        b,q=models(y,i,j,tr)
        np.testing.assert_array_equal(p[tr],q[tr])
        for key in a:np.testing.assert_array_equal(a[key][tr],b[key][tr])
    def test_positive_and_route_control(self):
        a=run(2203,'additive')['models']
        self.assertGreater(a['consensus_chart']['fresh_accuracy'],.95)
        self.assertLess(a['consensus_chart_wrong']['fresh_accuracy'],.8)
        self.assertEqual(a['consensus_chart']['unknown_accepted'],0.)
    def test_nonlinear_not_perfect(self):
        a=run(2203,'nonlinear')['models']
        self.assertGreater(a['consensus_chart']['fresh_accuracy'],a['paired']['fresh_accuracy'])
        self.assertLess(a['consensus_chart']['fresh_accuracy'],.95)
        self.assertGreater(a['consensus_chart']['unknown_accepted'],.05)
if __name__=='__main__':unittest.main()
