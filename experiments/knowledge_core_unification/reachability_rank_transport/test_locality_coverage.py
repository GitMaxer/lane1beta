import unittest
import numpy as np
from locality_coverage import coverage
from ranking import BUDGET, CERT_RADIUS, shell

class TestCoverage(unittest.TestCase):
    def test_exact_radius_boundary_and_empty_qualified(self):
        delta=BUDGET*CERT_RADIUS
        below=np.nextafter(delta,0.)
        above=np.nextafter(delta,np.inf)
        X=np.array([[0.],[below],[above]])
        g,q,n,nq=coverage(X,[0],[1,2],[True])
        self.assertEqual(g.tolist(),[True,False])
        self.assertEqual(q.tolist(),[True,False])
        self.assertLessEqual(n[0],CERT_RADIUS)
        self.assertGreater(n[1],CERT_RADIUS)
        g2,q2,n2,nq2=coverage(X,[0],[1,2],[False])
        np.testing.assert_array_equal(g,g2)
        self.assertFalse(q2.any())
        self.assertIsNone(nq2)
    def test_frozen_shell_geometry(self):
        X,A,V,Q=shell()
        g,q,n,nq=coverage(X,V,Q,np.ones(len(V),dtype=bool))
        self.assertEqual(int(g.sum()),76)
        np.testing.assert_array_equal(g,q)
        masks=[np.arange(len(V))<i for i in range(len(V)+1)]
        prev=np.zeros(len(Q),dtype=bool)
        for mask in masks:
            _,now,_,_=coverage(X,V,Q,mask)
            self.assertTrue(np.all(~prev | now))
            prev=now
    def test_malformed_admission(self):
        X=np.array([[0.],[.1],[.2]])
        for v,q,f in (([0.],[1],[True]),([0],[1],[1]),([0],[0],[True]),
                      ([0,0],[1],[True,True]),([0],[3],[True]),([0],[1],[])):
            with self.subTest(v=v,q=q,f=f):
                with self.assertRaises(ValueError): coverage(X,v,q,f)
    def test_local_failure_is_not_geometric_void(self):
        X=np.array([[0.],[.01],[.4]])
        geo,cert,_,_=coverage(X,[0],[1,2],[False])
        self.assertEqual(geo.tolist(),[True,False])
        self.assertEqual(cert.tolist(),[False,False])
if __name__=="__main__": unittest.main()
