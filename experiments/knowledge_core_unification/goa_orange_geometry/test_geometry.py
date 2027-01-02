import unittest
import numpy as np
from .geometry import (ProductChart, EffectBatch, ContextMetric, ChartRotation, assert_independent_batches)


def batch(chart, seed, prefix, weights, *, anchor=None, version='HKB-1', n=240):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,chart.width))*.22
    y=rng.normal(size=(n,chart.width))*.22
    c=rng.dirichlet(np.ones(len(weights)),size=n) if anchor is None else np.repeat(np.eye(len(weights))[[anchor]],n,axis=0)
    target=np.sum(chart.squared_components(x,y)*(c@weights),axis=-1)
    return EffectBatch(x,y,c,target,tuple(f'{prefix}:{i}' for i in range(n)),tuple(f'{prefix}:source:{i//4}' for i in range(n)),version)


class ChartTests(unittest.TestCase):
    def setUp(self):
        self.chart=ProductChart((3,3,2),(-.2,.3,0.))
        self.rng=np.random.default_rng(42)
        self.x=self.rng.normal(size=(100,8))*.2
        self.y=self.rng.normal(size=(100,8))*.2
        self.z=self.rng.normal(size=(100,8))*.2

    def test_exact_origins_radial_and_collinear(self):
        np.testing.assert_allclose(self.chart.squared_components(self.x, np.zeros(8)), np.stack([np.sum(b*b,axis=-1) for b in self.chart.blocks(self.x)],axis=-1),atol=2e-15)
        np.testing.assert_allclose(self.chart.squared_components(self.x,-self.x),4*self.chart.squared_components(self.x,np.zeros(8)),atol=2e-15)
        np.testing.assert_array_equal(self.chart.squared_components(self.x,self.x),np.zeros((100,3)))

    def test_triangle_symmetry_and_small_curvature_limit(self):
        a=np.sqrt(self.chart.squared_components(self.x,self.y))
        b=np.sqrt(self.chart.squared_components(self.y,self.z))
        c=np.sqrt(self.chart.squared_components(self.x,self.z))
        self.assertTrue(np.all(c<=a+b+1e-14))
        np.testing.assert_allclose(a,np.sqrt(self.chart.squared_components(self.y,self.x)),atol=2e-15)
        eps=ProductChart((3,3,2),(-1e-12,1e-12,0))
        euclidean=ProductChart((3,3,2),(0,0,0))
        np.testing.assert_allclose(eps.squared_components(self.x,self.y),euclidean.squared_components(self.x,self.y),rtol=1e-11,atol=1e-13)

    def test_explicit_ambient_law(self):
        obs=self.chart.squared_components(self.x,self.y)
        for i,(x,y,k) in enumerate(zip(self.chart.blocks(self.x),self.chart.blocks(self.y),self.chart.curvatures)):
            if k==0: continue
            s=np.sqrt(abs(k)); rx=np.linalg.norm(x,axis=1); ry=np.linalg.norm(y,axis=1)
            cos=np.sum(x*y,axis=1)/(rx*ry)
            if k<0:
                distance=np.arccosh(np.maximum(1,np.cosh(s*rx)*np.cosh(s*ry)-np.sinh(s*rx)*np.sinh(s*ry)*cos))/s
            else:
                distance=np.arccos(np.clip(np.cos(s*rx)*np.cos(s*ry)+np.sin(s*rx)*np.sin(s*ry)*cos,-1,1))/s
            np.testing.assert_allclose(obs[:,i],distance**2,atol=2e-14)

    def test_geodesic_interpolation(self):
        d=np.sqrt(self.chart.squared_components(self.x,self.y))
        for t in (0.,.125,.5,.75,1.):
            p=self.chart.interpolate(self.x,self.y,t)
            np.testing.assert_allclose(np.sqrt(self.chart.squared_components(self.x,p)),t*d,atol=2e-14)
            np.testing.assert_allclose(np.sqrt(self.chart.squared_components(p,self.y)),(1-t)*d,atol=2e-14)
        p=self.chart.interpolate(self.x,self.x,.25)
        np.testing.assert_allclose(p,self.x,atol=3e-16)

    def test_prepared_exact_and_stale_refusal(self):
        version='snapshot:1'
        x=self.chart.prepare(self.x,source_version=version)
        y=self.chart.prepare(self.y,source_version=version)
        q=self.chart.prepare(self.x[0],source_version=version)
        np.testing.assert_array_equal(x.squared_components(y,source_version=version),self.chart.squared_components(self.x,self.y))
        np.testing.assert_array_equal(q.squared_components(y,source_version=version),self.chart.squared_components(self.x[0],self.y))
        self.assertEqual(x.numeric_nbytes,self.x.nbytes+len(self.x)*2*2*8)
        with self.assertRaises(ValueError): x.squared_components(y,source_version='new')
        with self.assertRaises(ValueError): x.squared_components(self.chart.prepare(self.y,source_version='new'),source_version=version)
        with self.assertRaises(ValueError): x.squared_components(ProductChart((8,),(0,)).prepare(self.y,source_version=version),source_version=version)
        with self.assertRaises(ValueError): x._factors[0][0].setflags(write=True)

    def test_prepared_canonical_layout_and_broadcast(self):
        chart=ProductChart((24,24,16),(-1.,1.,0.))
        rng=np.random.default_rng(16); x=rng.normal(size=(6,64))*.1; y=rng.normal(size=(17,64))*.1
        xf=np.asfortranarray(x); yf=np.asfortranarray(y)
        direct=chart.squared_components(x[:,None,:],y[None,:,:])
        np.testing.assert_array_equal(direct,chart.squared_components(xf[:,None,:],yf[None,:,:]))
        pp=chart.prepare(xf[:,None,:],source_version='v').squared_components(chart.prepare(yf[None,:,:],source_version='v'),source_version='v')
        np.testing.assert_array_equal(direct,pp)

    def test_extreme_curvature_and_subprecision_refused(self):
        for k in (1e-320,-1e-320,1e100,-1e100):
            with self.assertRaises(ValueError): ProductChart((2,),(k,))
        for k in (0.,-1e-12,1e-12,1e12,-1e12):
            chart=ProductChart((2,),(k,))
            singular=np.array([1e-180,0.])
            with self.assertRaises(ValueError): chart.squared_components(singular,np.zeros(2))
            if k==0:
                x=chart.prepare(singular,source_version='s'); y=chart.prepare(np.zeros(2),source_version='s')
                with self.assertRaises(ValueError): x.squared_components(y,source_version='s')
            else:
                with self.assertRaises(ValueError): chart.prepare(singular,source_version='s')
        # Highest allowed |curvature|, at a scaled radius of 0.2 (inside chart).
        for k in (1e12,-1e12):
            chart=ProductChart((2,),(k,)); x=np.array([2e-7,0.]); y=np.array([0.,2e-7])
            self.assertGreater(float(chart.squared_components(x,y)[0]),0)
            np.testing.assert_array_equal(chart.prepare(x,source_version='s').squared_components(chart.prepare(y,source_version='s'),source_version='s'),chart.squared_components(x,y))

    def test_invalid_refused(self):
        with self.assertRaises(ValueError): self.chart.squared_components(np.ones(7),np.ones(7))
        with self.assertRaises(ValueError): self.chart.squared_components(np.full(8,np.nan),np.zeros(8))
        with self.assertRaises(ValueError): self.chart.squared_components(np.full(8,10.),np.zeros(8))
        with self.assertRaises(ValueError): ProductChart((2,),(np.inf,))
        with self.assertRaises(ValueError): self.chart.interpolate(self.x,self.y,1.3)

    def test_trainable_rotation_order_inverse_invariance(self):
        qs=[];ps=[]
        for d in self.chart.dims:
            def rr():
                q,_=np.linalg.qr(self.rng.normal(size=(d,d))); q[:,-1]*=np.linalg.det(q); return q
            qs.append(rr());ps.append(rr())
        r,s=ChartRotation(self.chart,tuple(qs)),ChartRotation(self.chart,tuple(ps))
        pred=ChartRotation.fit(self.chart,self.x,r.apply(self.x))
        np.testing.assert_allclose(pred.apply(self.y),r.apply(self.y),atol=2e-15)
        np.testing.assert_allclose(r.inverse().apply(r.apply(self.y)),self.y,atol=2e-15)
        np.testing.assert_allclose(r.then(s).apply(self.y),s.apply(r.apply(self.y)),atol=2e-15)
        self.assertGreater(float(np.linalg.norm(r.then(s).apply(self.y)-s.then(r).apply(self.y))),.1)
        np.testing.assert_allclose(self.chart.squared_components(r.apply(self.x),r.apply(self.y)),self.chart.squared_components(self.x,self.y),atol=2e-15)
        with self.assertRaises(ValueError): ChartRotation.fit(self.chart,np.zeros((8,8)),np.zeros((8,8)))
        with self.assertRaises(ValueError): r.matrices[0].setflags(write=True)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.chart=ProductChart((2,2,2),(-.2,.3,0.))
        self.truth=np.array([[1.2,.1,3.0],[.4,2.,.6],[2.5,1.2,.2]])
        self.train=batch(self.chart,1,'fit',self.truth,n=360)
        self.held=batch(self.chart,2,'held',self.truth,n=240)
        self.metric=ContextMetric.fit(self.chart,self.train,ridge=1e-8)

    def test_fit_unseen_pairs_and_contexts(self):
        assert_independent_batches(self.train,self.held)
        np.testing.assert_allclose(self.metric.weights,self.truth,atol=2e-7)
        p=self.metric.squared_distance(self.held.left,self.held.right,self.held.context,source_version='HKB-1')
        np.testing.assert_allclose(p,self.held.effect_squared,atol=2e-7)
        self.assertTrue(np.all(self.metric.weights>0))

    def test_stale_context_and_immutable(self):
        with self.assertRaises(ValueError): self.metric.squared_distance(self.held.left,self.held.right,self.held.context,source_version='new')
        with self.assertRaises(ValueError): self.metric.squared_distance(self.held.left,self.held.right,[.5,.4,.2],source_version='HKB-1')
        with self.assertRaises(ValueError): self.metric.squared_distance(self.held.left,self.held.right,[.7,.4,-.1],source_version='HKB-1')
        with self.assertRaises(ValueError): self.metric.weights.setflags(write=True)
        with self.assertRaises(ValueError): self.train.left.setflags(write=True)
        with self.assertRaises(ValueError): assert_independent_batches(self.train,self.train)

    def test_update_locality_and_improved_new_outcome(self):
        truth=self.truth.copy(); truth[1]=[3,4,1]
        new=batch(self.chart,3,'new',truth,anchor=1,n=240)
        heldnew=batch(self.chart,4,'heldnew',truth,anchor=1,n=240)
        old=batch(self.chart,5,'old',self.truth,anchor=0,n=240)
        before=self.metric.squared_distance(old.left,old.right,old.context,source_version='HKB-1')
        updated=self.metric.update_anchor(1,new,ridge=1e-8)
        after=updated.squared_distance(old.left,old.right,old.context,source_version='HKB-1')
        np.testing.assert_array_equal(before,after)
        np.testing.assert_array_equal(self.metric.weights[[0,2]],updated.weights[[0,2]])
        p0=self.metric.squared_distance(heldnew.left,heldnew.right,heldnew.context,source_version='HKB-1')
        p1=updated.squared_distance(heldnew.left,heldnew.right,heldnew.context,source_version='HKB-1')
        self.assertGreater(float(np.mean((p0-heldnew.effect_squared)**2)),1e-2)
        self.assertLess(float(np.mean((p1-heldnew.effect_squared)**2)),1e-10)
        with self.assertRaises(ValueError): updated.update_anchor(1,new)
        with self.assertRaises(ValueError): self.metric.update_anchor(1,self.held)

    def test_prepared_metric_and_anchor_revision(self):
        l=self.chart.prepare(self.held.left,source_version='HKB-1'); r=self.chart.prepare(self.held.right,source_version='HKB-1')
        p=self.metric.squared_distance(self.held.left,self.held.right,self.held.context,source_version='HKB-1')
        pp=self.metric.prepared_squared_distance(l,r,self.held.context,source_version='HKB-1')
        np.testing.assert_array_equal(p,pp)
        with self.assertRaises(ValueError): self.metric.prepared_squared_distance(l,r,self.held.context,source_version='new')

    def test_unidentified_anchor_refused(self):
        only0=batch(self.chart,3,'one-context',self.truth,anchor=0,n=120)
        with self.assertRaises(ValueError): ContextMetric.fit(self.chart,only0)
        z=np.zeros((12,self.chart.width)); c=np.repeat(np.eye(3)[[1]],12,axis=0)
        empty=EffectBatch(z,z,c,np.zeros(12),tuple(str(i) for i in range(12)),tuple('g'+str(i) for i in range(12)),'HKB-1')
        with self.assertRaises(ValueError): self.metric.update_anchor(1,empty)

    def test_source_groups_balanced(self):
        w=self.train.group_weights()
        for g in set(self.train.source_groups):
            np.testing.assert_allclose(sum(w[i] for i,h in enumerate(self.train.source_groups) if g==h),1.0,atol=0)


if __name__=='__main__': unittest.main()
