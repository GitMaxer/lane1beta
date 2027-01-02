import unittest
import numpy as np
from .geometry import EffectBatch,ProductChart,assert_independent_batches
from .conditional_curvature import ConditionalCurvatureMetric,GlobalHybridMetric,SplitEuclideanMetric,_fit_small_positive
from .benchmark import _reference_dist

SIG=((-1.,0.,0.),(1.,0.,0.),(0.,0.,0.));DIMS=(2,2,2);W=np.array([[1.7,.3,.2],[1.5,.4,.7],[1.2,.4,.1]])


def batch(seed,prefix,*,pure=True,n=360):
    rng=np.random.default_rng(seed);x=rng.normal(size=(n,6))*.3;y=rng.normal(size=(n,6))*.3
    c=np.eye(3)[rng.integers(0,3,n)] if pure else rng.dirichlet(np.ones(3),size=n)
    effects=[]
    for i,signature in enumerate(SIG):
        v=np.column_stack([_reference_dist(l,r,k) for l,r,k in zip(np.split(x,3,axis=-1),np.split(y,3,axis=-1),signature)])
        effects.append(v@W[i])
    target=np.sum(c*np.stack(effects,axis=1),axis=1)
    return EffectBatch(x,y,c,target,tuple(f'{prefix}:e:{i}' for i in range(n)),tuple(f'{prefix}:g:{i//4}' for i in range(n)),'context-charts-1')


class ConditionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=batch(48201,'fit');cls.held=batch(48211,'held',pure=False)
        cls.metric=ConditionalCurvatureMetric.fit(DIMS,SIG,cls.fit,ridge=1e-10)

    def test_conditional_effect_fit_unseen_mixtures(self):
        assert_independent_batches(self.fit,self.held)
        np.testing.assert_allclose(self.metric.weights,W,atol=2e-8)
        p=self.metric.squared_distance(self.held.left,self.held.right,self.held.context,source_version=self.held.source_version)
        np.testing.assert_allclose(p,self.held.effect_squared,atol=2e-8)
        with self.assertRaises(ValueError):ConditionalCurvatureMetric.fit(DIMS,SIG,self.held)

    def test_budget_global_and_euclidean_controls(self):
        global_=GlobalHybridMetric.fit(ProductChart(DIMS,(0.,0.,0.)),self.fit)
        flat=SplitEuclideanMetric.fit(DIMS,self.fit)
        self.assertEqual(self.metric.numeric_nbytes,176)
        self.assertEqual(global_.numeric_nbytes,self.metric.numeric_nbytes)
        self.assertEqual(flat.numeric_nbytes,self.metric.numeric_nbytes)
        for m in (global_,flat):
            v=m.squared_distance(self.held.left,self.held.right,self.held.context,source_version=self.held.source_version)
            self.assertTrue(np.all(v>=0))

    def test_active_chart_domain_and_exact_zero_share(self):
        x=np.array([1.58,0.,0.,0.,0.,0.]);y=np.zeros(6);v=self.held.source_version
        self.assertGreater(float(self.metric.squared_distance(x,y,[1,0,0],source_version=v)),0)
        self.assertGreater(float(self.metric.squared_distance(x,y,[.7,0,.3],source_version=v)),0)
        self.assertGreater(float(self.metric.squared_distance(x*.99,y,[0,1,0],source_version=v)),0)
        for c in ([0,1,0],[.5,1e-12,.5-1e-12],[.2,.3,.5]):
            with self.assertRaises(ValueError):self.metric.squared_distance(x,y,c,source_version=v)
        with self.assertRaises(ValueError):self.metric.squared_distance(np.stack((x,x)),y,[[1,0,0],[0,1,0]],source_version=v)
        with self.assertRaises(ValueError):self.metric.squared_distance(x,y,[.5,0,.4],source_version=v)
        with self.assertRaises(ValueError):self.metric.squared_distance(x,y,[1,0,0],source_version='obsolete')

    def test_fixed_context_metric_and_source_unchanged(self):
        a=self.held.left[:40];b=self.held.right[:40];c=self.held.left[40:80];ctx=[.4,.2,.4];before=a.tobytes();v=self.held.source_version
        d=lambda x,y:np.sqrt(self.metric.squared_distance(x,y,ctx,source_version=v))
        np.testing.assert_allclose(d(a,b),d(b,a),atol=2e-14);np.testing.assert_array_equal(d(a,a),np.zeros(len(a)))
        self.assertTrue(np.all(d(a,c)<=d(a,b)+d(b,c)+1e-13));self.assertEqual(a.tobytes(),before)
        with self.assertRaises(ValueError):self.metric.weights.setflags(write=True)

    def test_small_positive_exact_duplicate_features(self):
        x=np.arange(1.,21.);d=np.column_stack((x,x));y=5*x
        w=_fit_small_positive(d,y,.001,1e-5)
        self.assertAlmostEqual(float(w[0]),float(w[1]),places=7)
        self.assertAlmostEqual(float(w.sum()),5.,places=5)
        z=_fit_small_positive(np.eye(3),[-1.,2.,-3.],.001,1e-5)
        self.assertAlmostEqual(z[0],1e-5);self.assertAlmostEqual(z[2],1e-5);self.assertGreater(z[1],1.)

if __name__=='__main__':unittest.main()
