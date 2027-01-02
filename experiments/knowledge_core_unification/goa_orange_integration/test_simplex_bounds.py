import unittest
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .simplex_bounds import simplex_distance
from .partial_distance import bounds

class SimplexTests(unittest.TestCase):
    def test_feasible_random_simplex_points_and_tightening(self):
        rng=np.random.default_rng(42);strict=0
        for _ in range(50):
            Q=np.linalg.qr(rng.normal(size=(6,6)))[0][:,:3].T;origin=rng.normal(0,.01,6);p=(rng.dirichlet(np.ones(3),size=3)@_SIMPLEX).ravel();query=(rng.dirichlet(np.ones(3),size=3)@_SIMPLEX).ravel();z=Q@(p-origin);err=rng.normal(size=3);err=err/np.linalg.norm(err)*.02;z+=err
            a=bounds(Q,origin,z,query,radius=np.sqrt(2.),epsilon=.03);b=simplex_distance(Q,origin,z,query,epsilon=.03)
            d=np.sum((p-query)**2);self.assertLessEqual(b.distance.lower,d);self.assertLessEqual(d,b.distance.upper)
            self.assertTrue(np.all(p>=np.asarray(b.lower_coordinate)-1e-12)and np.all(p<=np.asarray(b.upper_coordinate)+1e-12))
            self.assertLessEqual(b.distance.upper,a.upper+1e-10);self.assertGreaterEqual(b.distance.lower,a.lower-1e-10)
            strict+=b.distance.upper<a.upper-1e-9
        # Random overlap need not benefit. A known near-vertex coordinate in
        # a single simplex constrains its unknown second coordinate sharply.
        Q=np.array([[1.,0.]]);x=_SIMPLEX[0];z=np.array([x[0]])
        a=bounds(Q,np.zeros(2),z,x,radius=np.sqrt(2/3),epsilon=.001);b=simplex_distance(Q,np.zeros(2),z,x,epsilon=.001)
        self.assertLess(b.distance.upper,a.upper)

    def test_incompatible_and_invalid_query(self):
        Q=np.eye(2);o=np.zeros(2)
        with self.assertRaises(ValueError):simplex_distance(Q,o,[.9,.9],[0.,0.],epsilon=0.)
        with self.assertRaises(ValueError):simplex_distance(Q,o,[0.,0.],[.6,.5],epsilon=0.)

if __name__=='__main__':unittest.main()
