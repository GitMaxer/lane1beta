import unittest
import numpy as np
from .spd_observed_geometry import (moments,decode,pack,unpack,matrix_function,bures_components,flat,rotate,fit_weights,score)
from .benchmark_pamap2_spd_geometry import make_triplets,random_rotation,pair_features


class SPDObservedGeometryTest(unittest.TestCase):
    def test_exact_diagonal_bures_and_frobenius_pack(self):
        c=np.stack([np.diag([1.,4.,9.]),np.diag([4.,9.,16.])])
        m=np.array([[0.,0.,0.],[1.,2.,3.]])
        v=np.c_[m,pack(c)];mm,cc=decode(v)
        np.testing.assert_array_equal(mm,m);np.testing.assert_array_equal(cc,c)
        r=matrix_function(c,'root')
        d=bures_components(m,c,r,[0,0],[1,0])
        np.testing.assert_allclose(d,[[14,3],[0,0]],atol=1e-12)
        a=np.array([[1,.2,.3],[.2,2,.4],[.3,.4,3.]])
        self.assertAlmostEqual(np.linalg.norm(pack(a)),np.linalg.norm(a))
        np.testing.assert_allclose(unpack(pack(a)),a,atol=1e-14)
        with self.assertRaises(ValueError):decode(np.zeros((1,9)))

    def test_common_and_independent_rotation_laws(self):
        rng=np.random.default_rng(42);raw=rng.normal(size=(8,100,3))*3;raw[:,:,2]+=9.8
        v=moments(raw);R=random_rotation(91);u=rotate(v,R)
        T=np.array([[0,1,2],[4,2,7]])
        for k in ('raw','root','log','bures'):
            a=pair_features(v,T,k);b=pair_features(u,T,k)
            for i in (0,1):np.testing.assert_allclose(a[i].sum(1),b[i].sum(1),rtol=1e-10,atol=1e-12)
        uu=np.stack([rotate(v[i],random_rotation(55+i))for i in range(len(v))])
        for kind in ('invariant','spectral'):
            np.testing.assert_allclose(flat(v,kind),flat(uu,kind),atol=1e-10,rtol=1e-10)
        m,c=decode(v);r=matrix_function(c,'root')
        a=bures_components(m,c,r,[0,1],[1,0])
        np.testing.assert_allclose(a[0],a[1],atol=1e-12)

    def test_noncommuting_covariance_and_positive_weights(self):
        rng=np.random.default_rng(11);a=rng.normal(size=(2,3,3));c=a@a.transpose(0,2,1)+.1*np.eye(3);m=np.zeros((2,3));r=matrix_function(c,'root')
        d=bures_components(m,c,r,[0],[1]);self.assertGreater(d[0,1],0)
        np.testing.assert_allclose(d,bures_components(m,c,r,[1],[0]),rtol=1e-11,atol=1e-11)
        near=np.tile([0.,1.],(24,1));far=np.tile([2.,0.],(24,1));g=np.repeat([1,2,3],8)
        w,s=fit_weights(near,far,g,.02)
        self.assertTrue(s['converged']);self.assertTrue(np.all(w>0));self.assertTrue(np.all(score(near,far,w)>0))

    def test_actual_category_teacher_separate_candidate_actor(self):
        a=np.repeat([1,2,3],12);k=np.tile(np.repeat([1,2,3],4),3)
        T,g=make_triplets(a,k,[1,2,3],3,16,42)
        self.assertEqual(len(T),48)
        self.assertTrue(np.all(k[T]!=3));self.assertTrue(np.all(a[T[:,0]]!=a[T[:,1]]))
        self.assertTrue(np.all(a[T[:,1]]==a[T[:,2]]));self.assertTrue(np.all(k[T[:,0]]==k[T[:,1]]));self.assertTrue(np.all(k[T[:,0]]!=k[T[:,2]]))
