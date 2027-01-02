import unittest
import numpy as np
from .adaptive_fpe_spectral import (bank,transform,finite_distance,feature,gaussian_distance,spectral_objective,fit_adaptive,metric)


class AdaptiveFPETest(unittest.TestCase):
    def test_exact_finite_real_features_and_nested_bank(self):
        r=np.random.default_rng(42);x=r.normal(size=(30,6));y=r.normal(size=(30,6));v=r.normal(size=6)*.1
        for kind in ('random','halton','harmonic'):
            b=bank(kind,128,42);np.testing.assert_array_equal(b[:32],bank(kind,32,42))
            for m in (32,128):
                omega=transform(b[:m],v,1.3);a=feature(x,omega);c=feature(y,omega)
                self.assertEqual(a.shape,(30,m*2));np.testing.assert_allclose(np.sum(a*a,1),1.,atol=1e-14)
                np.testing.assert_allclose(finite_distance(x-y,omega),np.sum((a-c)**2,1),rtol=1e-12,atol=1e-12)
                np.testing.assert_array_equal(finite_distance(np.zeros((1,6)),omega),[0.])
        np.testing.assert_array_equal(gaussian_distance(np.zeros((1,6)),v,1.3),[0.])

    def test_analytic_spectral_gradient(self):
        r=np.random.default_rng(11);n=r.normal(size=(30,6));f=r.normal(size=(30,6));w=np.ones(30)/30
        omega=bank('random',32,5);a=r.normal(size=7)*.2
        _,g=spectral_objective(a,n,f,w,omega,1.3);approx=[]
        for i in range(7):
            delta=np.zeros(7);delta[i]=1e-6
            approx.append((spectral_objective(a+delta,n,f,w,omega,1.3)[0]-spectral_objective(a-delta,n,f,w,omega,1.3)[0])/2e-6)
        np.testing.assert_allclose(g,approx,atol=2e-8,rtol=2e-6)

    def test_bounded_source_only_fit_and_normalized_metric(self):
        r=np.random.default_rng(42);a=r.normal(size=(90,6));b=r.normal(size=(90,6));g=np.repeat([1,2,3],30);omega=bank('random',32,111);v=np.array([.7,0,0,0,0,0])
        teacher=finite_distance(b,transform(omega,v,2.))-finite_distance(a,transform(omega,v,2.))
        n=np.where((teacher>0)[:,None],a,b);f=np.where((teacher>0)[:,None],b,a)
        u,h,st=fit_adaptive(n,f,g,omega,1.,7)
        self.assertLess(np.linalg.norm(u),1);self.assertGreaterEqual(h,.5);self.assertLessEqual(h,2)
        m=metric(omega,u,h,'finite',a,b,g);self.assertEqual(m.real_dims,64);self.assertEqual(m.prepared_nbytes,32*6*8+8)
        self.assertAlmostEqual(np.mean(.5*(m.distance(a)+m.distance(b))),1.,places=12)
        u2,h2,_=fit_adaptive(n,f,g,omega,1.,7,False);np.testing.assert_array_equal(u2,np.zeros(6));self.assertTrue(.5<=h2<=2)
        q=metric(np.empty((0,6)),u,h,'gaussian',a,b,g);self.assertEqual(q.real_dims,0)
        self.assertTrue(np.all(q.distance(a)>=0))

    def test_source_displacement_and_bandwidth_validation(self):
        b=bank('random',32,7)
        with self.assertRaises(ValueError):finite_distance(np.zeros((3,12)),b)
        with self.assertRaises(ValueError):bank('random',24,7)
