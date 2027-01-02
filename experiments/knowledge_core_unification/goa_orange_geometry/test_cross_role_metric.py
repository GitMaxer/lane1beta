import importlib.util,unittest
from types import SimpleNamespace
import numpy as np
from .cross_role_metric import (CrossRoleMetric,MODES,PARAMS,role_features,design,fit_metric,_svec,_smat,inventory_digest)

HAS_SCIPY=importlib.util.find_spec('scipy') is not None


def make_batch(seed=42,n=180):
    rng=np.random.default_rng(seed);a=rng.normal(size=(n,18));b=rng.normal(size=(n,18));c=np.arange(n)%3;g=tuple(f'actor{i%5}' for i in range(n));return SimpleNamespace(near=a,far=b,context=c,groups=g,version='source-v1')


def teacher_batch(seed=4,n=90):
    r=np.random.default_rng(seed);c=np.arange(n)%3;near=np.empty((n,3,6));far=np.empty_like(near)
    for i,j in enumerate(c):
        a=(j+1)%3;b=(j+2)%3;v=r.normal(size=6);u=r.normal(size=6);near[i,a]=v;near[i,b]=v;near[i,j]=u;far[i]=near[i];far[i,b]=-v
    return SimpleNamespace(near=near.reshape(n,18),far=far.reshape(n,18),context=c,groups=tuple(f'actor{i%5}' for i in range(n)),version='controlled-source')


class CrossRoleMetricTests(unittest.TestCase):
    def test_laplacian_equivalence_positive_mixture_and_pins(self):
        r=np.random.default_rng(42);c=np.array([[1.,2.,3.,.5,.7,.9],[.7,1.,.8,.2,.3,.4],[1.,1.,1.,0.,0.,0.]]);m=CrossRoleMetric('laplacian6',c,'source','a'*64,.02);d=r.normal(size=(80,18));ctx=np.arange(len(d))%3
        direct=m.distance(d,ctx,source_version='source',expected_digest=m.digest);q=np.array([m.role_matrix(j) for j in ctx]);mat=np.einsum('nbi,nbc,nci->n',d.reshape(-1,3,6),q,d.reshape(-1,3,6));np.testing.assert_allclose(direct,mat,atol=2e-14,rtol=2e-14);self.assertTrue(np.all(direct>0));self.assertEqual(m.numeric_bytes,144)
        mix=np.tile([.2,.3,.5],(len(d),1));manual=sum(mix[:,j]*m.distance(d,np.full(len(d),j),source_version='source') for j in range(3));np.testing.assert_allclose(m.distance(d,mix,source_version='source'),manual,atol=2e-14,rtol=2e-14)
        np.testing.assert_array_equal(m.squared_distance(d,d,ctx,source_version='source'),np.zeros(len(d)))
        with self.assertRaises(ValueError):m.distance(d,ctx,source_version='stale')
        with self.assertRaises(ValueError):m.distance(d,ctx,source_version='source',expected_digest='b'*64)
        with self.assertRaises(ValueError):m.coefficients.flags.writeable=True
        with self.assertRaises(ValueError):CrossRoleMetric('laplacian6',-c,'source','a'*64,.02)

    def test_symmetric_features_and_invariance(self):
        r=np.random.default_rng(12);a=r.normal(size=(30,18));q=r.normal(size=(3,3));q=q.T@q+np.eye(3);v=_svec(q);np.testing.assert_allclose(_smat(v,3),q,atol=1e-15,rtol=0);rr=a.reshape(-1,3,6);np.testing.assert_allclose(role_features(a,'role_psd6')@v,np.einsum('nbi,bc,nci->n',rr,q,rr),atol=2e-13,rtol=2e-14)
        Q=r.normal(size=(18,18));Q=Q.T@Q+np.eye(18);np.testing.assert_allclose(role_features(a,'full_psd18')@_svec(Q),np.einsum('ni,ij,nj->n',a,Q,a),atol=1e-12,rtol=2e-14)
        perm=[0,1,2,3,4,5,7,8,6,10,11,9,14,12,13,17,15,16]
        for mode in ('product3','diagonal6'):np.testing.assert_allclose(role_features(a,mode),role_features(a[:,perm],mode),atol=1e-14,rtol=0)
        self.assertGreater(np.max(np.abs(role_features(a,'laplacian6')-role_features(a[:,perm],'laplacian6'))),.1)

    @unittest.skipUnless(HAS_SCIPY,'detached positive fit requires scipy')
    def test_controlled_cross_role_teacher_and_equal_budget(self):
        a=teacher_batch(4);b=teacher_batch(7);lap,s=fit_metric(a,'laplacian6',.002);diag,t=fit_metric(a,'diagonal6',.002);psd,p=fit_metric(a,'role_psd6',.002)
        self.assertTrue(all(x['converged'] for x in s+t+p));self.assertEqual(lap.numeric_bytes,diag.numeric_bytes);self.assertEqual(psd.numeric_bytes,lap.numeric_bytes);self.assertTrue(np.all(lap.margin(b)>0));self.assertTrue(np.all(psd.margin(b)>0));np.testing.assert_array_equal(diag.margin(b),np.zeros(len(b.near)));self.assertGreater(np.sum(lap.coefficients[:,3:]),0.)

    @unittest.skipUnless(HAS_SCIPY,'detached positive fit requires scipy')
    def test_frozen_context_locality_and_full_psd(self):
        a=make_batch();lap,s=fit_metric(a,'laplacian6',.02);x=a.near.copy();y=a.far.copy();j=np.flatnonzero(a.context==2);x[j],y[j]=y[j].copy(),x[j].copy();b=SimpleNamespace(near=x,far=y,context=a.context,groups=a.groups,version='source-v2');new,t=fit_metric(b,'laplacian6',.02);np.testing.assert_array_equal(lap.coefficients[:2],new.coefficients[:2]);self.assertNotEqual(lap.fit_digest,new.fit_digest);self.assertNotEqual(inventory_digest(a),inventory_digest(b));same=a.context!=2;np.testing.assert_array_equal(lap.margin(a)[same],new.margin(b)[same]);
        with self.assertRaises(ValueError):lap.margin(b)
        p,z=fit_metric(a,'full_psd18',.02);self.assertEqual(p.numeric_bytes,4104);self.assertTrue(all(r['converged'] for r in z));self.assertTrue(np.all(p.distance(a.near,a.context,source_version=a.version)>0))

if __name__=='__main__':unittest.main()
