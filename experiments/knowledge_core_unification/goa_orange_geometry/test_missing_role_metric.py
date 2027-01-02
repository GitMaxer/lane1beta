import importlib.util,unittest
import numpy as np
from .missing_role_metric import MissingBatch,MissingRoleMetric,observed_roles,ROLE_MAP,features,design,fit_metric,fit_future_affine

HAS_SCIPY=importlib.util.find_spec('scipy') is not None


class MissingRoleTests(unittest.TestCase):
    def test_literal_roles_positive_distance_and_no_padding(self):
        r=np.random.default_rng(42);d=r.normal(size=(30,12));c=np.arange(30)%3;roles=ROLE_MAP[c];v=np.array([[1.,2.,.5],[.7,1.,.2],[1.,1.,0.]]);m=MissingRoleMetric('coupled3',v,'source','a'*64,.02);z=d.reshape(-1,2,6);manual=v[c,0]*np.sum(z[:,0]**2,axis=1)+v[c,1]*np.sum(z[:,1]**2,axis=1)+v[c,2]*np.sum((z[:,0]-z[:,1])**2,axis=1);np.testing.assert_allclose(m.distance(d,c,roles,source_version='source'),manual,atol=2e-14,rtol=0);self.assertEqual(m.numeric_bytes,72);self.assertTrue(np.all(manual>0));
        with self.assertRaises(ValueError):m.distance(d,c,roles[:,::-1],source_version='source')
        with self.assertRaises(ValueError):m.distance(np.zeros((30,18)),c,roles,source_version='source')
        with self.assertRaises(ValueError):m.distance(d,c,roles,source_version='stale')
        with self.assertRaises(ValueError):m.coefficients.flags.writeable=True
        with self.assertRaises(ValueError):MissingBatch(d,d,c,roles[:,::-1],tuple('a' for _ in c),'source')

    def test_two_role_psd_and_group_permutation(self):
        r=np.random.default_rng(2);d=r.normal(size=(20,12));z=d.reshape(-1,2,6);q=np.array([[2.,-.3],[-.3,1.]])
        v=np.tile([q[0,0],q[0,1]*np.sqrt(2),q[1,1]],(3,1));c=np.arange(20)%3;m=MissingRoleMetric('role_psd2',v,'source','b'*64,.02);np.testing.assert_allclose(m.distance(d,c,ROLE_MAP[c],source_version='source'),np.einsum('nbi,bc,nci->n',z,q,z),atol=2e-14,rtol=2e-14)
        perm=[0,1,2,3,4,5,7,8,6,10,11,9]
        for mode in ('product2','diag4','diag3_shared_mean','diag3_shared_std'):np.testing.assert_allclose(features(d,mode),features(d[:,perm],mode),atol=1e-14,rtol=0)
        self.assertGreater(np.max(np.abs(features(d,'coupled3')-features(d[:,perm],'coupled3'))),.1)

    @unittest.skipUnless(HAS_SCIPY,'detached fit requires scipy')
    def test_controlled_missing_role_coupling_and_equal_budget(self):
        r=np.random.default_rng(9);n=90;v=r.normal(size=(n,6));near=np.c_[v,v];far=np.c_[v,-v];c=np.arange(n)%3;b=MissingBatch(near,far,c,ROLE_MAP[c],tuple(f'a{i%5}' for i in range(n)),'source');
        l,ls=fit_metric(b,'coupled3',.002);p,ps=fit_metric(b,'role_psd2',.002);d,ds=fit_metric(b,'diag3_shared_std',.002);self.assertEqual(l.numeric_bytes,p.numeric_bytes);self.assertEqual(l.numeric_bytes,d.numeric_bytes);self.assertTrue(all(x['converged'] for x in ls+ps+ds));self.assertTrue(np.all(l.margin(b)>0));self.assertTrue(np.all(p.margin(b)>0));np.testing.assert_array_equal(d.margin(b),np.zeros(n))

    def test_no_current_target_poison_and_inferred_affine_separation(self):
        # Import benchmark helpers only; no root G30 module needed for unit fixtures.
        from .benchmark_missing_role_metric import context_views,_context_triplets
        r=np.random.default_rng(12);rows=[]
        for a in range(1,11):
            for k in range(1,4):
                for i in range(4):rows.append((a,k,i*100,r.normal(size=(3,6)),r.normal(size=(3,6))))
        people=(range(1,6),range(6,8),range(8,11));views=[]
        for target in range(3):
            v,xs,ys=context_views(rows,people,2,target,'source');p=[]
            for row in rows:
                x=row[3].copy();x[target]=np.nan;p.append((*row[:3],x,row[4]))
            q,xx,yy=context_views(p,people,2,target,'source');np.testing.assert_array_equal(xs,xx);np.testing.assert_array_equal(ys,yy)
            for j,(a,b) in enumerate(zip(v,q)):
                self.assertEqual(a.digest,b.digest);self.assertEqual(a.x.shape[1],12);t,n=_context_triplets(a,7,j);u,m=_context_triplets(b,7,j);self.assertEqual(t.digest,u.digest)
            views.append(v[0])
        model,status=fit_future_affine(views,.02,'source');self.assertEqual(model.numeric_bytes,1872);a=views[0];p=model.predict(a.x,0,a.roles,source_version='source');self.assertEqual(p.shape,a.y.shape)
        with self.assertRaises(ValueError):model.predict(a.x,0,a.roles[::-1],source_version='source')
        with self.assertRaises(ValueError):model.predict(np.zeros((len(a.x),18)),0,a.roles,source_version='source')

if __name__=='__main__':unittest.main()
