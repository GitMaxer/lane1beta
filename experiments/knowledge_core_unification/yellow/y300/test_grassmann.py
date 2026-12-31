import unittest
import numpy as np
from .grassmann import geodesic,chordal
class Tests(unittest.TestCase):
    def test_endpoints_and_gauge(self):
        a=np.eye(5)[:,:2];b=a.copy();b[:,0]=np.array([.6,0,.8,0,0]);b[:,1]=[0,.8,0,.6,0]
        rot=np.array([[0.,-1.],[1.,0.]])
        for method in (geodesic,chordal):
            for w in (0.,.3,.5,1.):
                x=method(a,b,w);y=method(a@rot,b@rot.T,w)
                np.testing.assert_allclose(x@x.T,y@y.T,atol=1e-10)
            np.testing.assert_allclose(method(a,b,0)@method(a,b,0).T,a@a.T,atol=1e-12)
            np.testing.assert_allclose(method(a,b,1)@method(a,b,1).T,b@b.T,atol=1e-12)
        with self.assertRaises(ValueError):geodesic(a,np.eye(5)[:,2:4],.5)
        with self.assertRaises(ValueError):chordal(a,np.eye(5)[:,2:4],.5)
