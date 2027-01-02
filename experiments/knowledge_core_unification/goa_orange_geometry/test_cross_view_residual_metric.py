import unittest
import numpy as np
from .cross_view_residual_metric import (observed_pair,source_scale,triplets,deltas,other_teacher,teacher_digest,fit_metric,rank1_objective)
from .benchmark_cross_view_residual_metric import fit_context,source_poison


class CrossViewMetricTest(unittest.TestCase):
    def fixture(self):
        r=np.random.default_rng(42);n=60;a=r.random((n,3,6));actors=np.repeat([1,2,3],20);act=np.tile(np.arange(20)%5+1,3);t=np.tile(np.arange(20),3)
        return a,actors,act,t

    def test_source_only_view_and_opposite_teacher(self):
        x,g,k,t=self.fixture();v=observed_pair(x,g,k,t,1)
        p=x.copy();p[:,1,:]=np.nan
        self.assertEqual(v.digest,observed_pair(p,g,k,t,1).digest)
        self.assertEqual(v.digest,source_poison(x,g,k,t,1).digest)
        sc=source_scale(v);T,a=triplets(v,32,12);n,f=deltas(v,T,sc)
        near,far,valid=other_teacher(n,f,0)
        self.assertTrue(len(near)>0);self.assertEqual(len(near),valid.sum())
        d1=np.sum(n[:,1,:]**2,1);d2=np.sum(f[:,1,:]**2,1)
        np.testing.assert_array_equal(near,np.where((d2>d1)[:,None],n[:,0,:],f[:,0,:])[valid])

    def test_rank1_gradient_and_positive_bounds(self):
        rng=np.random.default_rng(42);n=rng.normal(size=(30,6));f=rng.normal(size=(30,6));w=np.ones(30)/30;a=rng.normal(size=6)
        _,g=rank1_objective(a,n,f,w,.02);approx=[]
        for i in range(6):
            d=np.zeros(6);d[i]=1e-6
            approx.append((rank1_objective(a+d,n,f,w,.02)[0]-rank1_objective(a-d,n,f,w,.02)[0])/2e-6)
        np.testing.assert_allclose(g,approx,atol=1e-8,rtol=1e-6)

    def test_all_metrics_finite_normalized_and_budget(self):
        x,g,k,t=self.fixture();v=observed_pair(x,g,k,t,0);sc=source_scale(v);T,ag=triplets(v,32,12);a,b=deltas(v,T,sc);n,f,ok=other_teacher(a,b,0)
        for mode in ('euclidean','raw_euclidean','whitened','diagonal','random_rank1','pca_rank1','learned_rank1','full_psd'):
            m,st=fit_metric(mode,n,f,ag[ok],a[:,0],b[:,0],ag,v.values[:,0]/sc[0],g,sc[0],.02,123)
            self.assertTrue(np.all(m.distance(a[:,0])>=0))
            self.assertAlmostEqual(np.mean(.5*(m.distance(a[:,0])+m.distance(b[:,0]))),1.,places=10)
            if mode.endswith('rank1'):self.assertLessEqual(np.linalg.norm(m.coeff),2);self.assertEqual(m.nbytes,56)

    def test_fit_context_has_no_future_target_api(self):
        x,g,k,t=self.fixture();f=observed_pair(x,g,k,t,2)
        r=np.random.default_rng(42);c=observed_pair(r.random((40,3,6)),np.repeat([4,5],20),np.tile(np.arange(20)%5+1,2),np.tile(np.arange(20),2),2)
        out=fit_context(f,c,100);self.assertEqual(out['fit_digest'],f.digest);self.assertEqual(out['cal_digest'],c.digest)
        self.assertEqual(len(out['models']),2)
        # Controlled repeat source teacher digest only from observed pair.
        a,b=deltas(f,out['fit_triples'],out['scales']);n,far,ok=other_teacher(a,b,0)
        groups=f.actors[out['fit_triples'][:,0]]
        self.assertEqual(teacher_digest(n,far,groups[ok]),out['fit_records'][0]['fit_teacher_sha256'])
