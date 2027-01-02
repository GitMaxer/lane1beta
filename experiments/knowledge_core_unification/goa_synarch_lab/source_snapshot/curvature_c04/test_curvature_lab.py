import unittest
import numpy as np
from curvature_lab import *
class Tests(unittest.TestCase):
    def test_distance_only_exact_training_formula(self):
        rng=np.random.default_rng(39)
        for metric in METRICS:
            x=project(rng.normal(0,.15,(80,6)),metric)
            y=project(rng.normal(0,.15,(80,6)),metric)
            np.testing.assert_array_equal(distances(x,y,metric),metric_grad(x,y,metric)[0])
    def test_distance_gradients(self):
        rng=np.random.default_rng(42)
        for metric in ('E','H','C'):
            x=rng.normal(0,.15,(4,3));y=rng.normal(0,.15,(4,3));v=rng.normal(size=x.shape)
            d,g,_=metric_grad(x,y,metric);h=1e-6
            fd=(distances(x+h*v,y,metric)-distances(x-h*v,y,metric))/(2*h)
            np.testing.assert_allclose(fd,np.sum(g*v,axis=1),rtol=2e-4,atol=2e-5)
        x=project(rng.normal(size=(4,3)),'S');y=project(rng.normal(size=(4,3)),'S')
        v=rng.normal(size=x.shape);v-=np.sum(v*x,axis=1,keepdims=True)*x
        h=1e-6;_,g,_=metric_grad(x,y,'S')
        fd=(distances(project(x+h*v,'S'),y,'S')-distances(project(x-h*v,'S'),y,'S'))/(2*h)
        np.testing.assert_allclose(fd,np.sum(g*v,axis=1),rtol=2e-4,atol=2e-5)
    def test_equal_split_storage_and_projection(self):
        g=graph_world(899,'tree');f=fit_graph(g,901,steps=20)
        a=f['factors'][0]
        self.assertEqual(len(a['models']),4)
        self.assertEqual(len({m.points.nbytes for m in a['models'].values()}),1)
        self.assertTrue(all(m.points.dtype==np.float32 for m in a['models'].values()))
        self.assertTrue(np.all(np.linalg.norm(a['models']['H'].points,axis=1)<1))
        np.testing.assert_allclose(np.linalg.norm(a['models']['S'].points,axis=1),1,atol=1e-6)
        for m in a['models'].values():self.assertTrue(np.isfinite(m.val_rmse) and np.isfinite(m.held_rmse))
    def test_quotient_exact_and_held_pair_candidates(self):
        g=graph_world(903,'mixed');f=fit_graph(g,905,steps=20)
        self.assertIsNotNone(f);self.assertEqual(len(f['factors']),2)
        q=queries_for(f,906);self.assertTrue(q)
        for s,c,w in q:
            self.assertEqual(len(c),12)
            a,_,_,_=exact_query(f,(s,c,w));b,_,_,_=exact_query(f,(s,c,w),True);np.testing.assert_array_equal(a,b)
            for k in c:
                self.assertTrue(any(w[j]>0 and tuple(sorted((f['mapping'][s,j],f['mapping'][k,j])))in
                    {tuple(sorted(z))for z in zip(ff['groups'][2][0],ff['groups'][2][1])}
                    for j,ff in enumerate(f['factors'])))
    def test_revision_requires_requalification(self):
        g=graph_world(907,'cycle');f=fit_graph(g,908,steps=20)
        new,_=revise(g,909)
        with self.assertRaisesRegex(ValueError,'stale_geometry'):require_current_geometry(f,new)
        self.assertTrue(require_current_geometry(f,g))
    def test_withheld_edge_never_observed_proof_and_public_labels(self):
        g=graph_world(910,'mixed')
        r=withheld_trial(g,911,steps=20)
        self.assertEqual(r['missing_edges'],r['unknown_exact_observed'])
        self.assertTrue(r['public_label_factorization_available'])
        self.assertIn('public_label_factor_exact',r['scores'])
    def test_scaled_factor_product_same_storage(self):
        g=graph_world(913,'mixed');f=fit_graph(g,914,steps=20)
        s=model_summary(f);self.assertEqual(s['storage']['equal_coord_bytes'],g.n*24+16)
        q=queries_for(f,915)
        for ch in (('E','E'),('H','C')):
            p,ops=geom_query(f,q[0],ch);self.assertEqual(len(p),12);self.assertLessEqual(ops,24)
if __name__=='__main__':unittest.main()
