import math,unittest
import numpy as np
from .predictive_geometry_uncertainty import (group_weights,rank_group_max,fit_shape,coverage,nearest_distance)
from .benchmark_predictive_geometry import fit_cross,predict


class GeometryUncertaintyTest(unittest.TestCase):
    def test_exact_actor_rank_not_rows(self):
        groups=np.repeat(np.arange(20),2)
        s=np.repeat(np.arange(20),2).astype(float);s[::2]*=.5
        self.assertEqual(rank_group_max(s,groups), (18.,19,20))
        # Replicating one group's existing rows does not change order statistic.
        self.assertEqual(rank_group_max(np.r_[s,s[:2]],np.r_[groups,groups[:2]]),(18.,19,20))
        self.assertEqual(rank_group_max(np.arange(8),np.arange(8)),(math.inf,9,8))
        with self.assertRaises(ValueError):rank_group_max([-1],[0])
        np.testing.assert_allclose([group_weights(groups)[groups==k].sum() for k in range(20)],.05)

    def test_compact_conditional_and_global_positive(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(10),40)
        x=np.ones((len(g),12));x[1::2,:8]=5
        r=rng.normal(size=x.shape);r[1::2,:6]*=4;r[::2,6:]*=4
        m=fit_shape('conditional_diag',x,r,g);b=fit_shape('global_block3',x,r,g)
        self.assertEqual(m.coeffs,b.coeffs);self.assertEqual(m.nbytes,b.nbytes+8)
        self.assertGreater(m.cov[0][9,9],m.cov[1][9,9])
        self.assertGreater(m.cov[1][2,2],m.cov[0][2,2])
        for k,c in enumerate(m.cov):
            ix=m.cells(x)==k
            a=np.sqrt(np.einsum('bi,ij,bj->b',r[ix],np.linalg.inv(c),r[ix]))
            np.testing.assert_allclose(m.statistics(x,r)[0][ix],a)
        with self.assertRaises(ValueError):m.packed[0][0]=3
        with self.assertRaises(ValueError):fit_shape('conditional_diag',np.zeros_like(x),r,g)

    def test_shapes_equal_dimensions_and_source_scope(self):
        rng=np.random.default_rng(7);g=np.repeat(np.arange(6),12);x=rng.random((len(g),12));r=rng.normal(size=x.shape)
        for k in ('global_sphere','global_diag','global_block3','global_full','conditional_sphere','conditional_diag','conditional_full'):
            obj=fit_shape(k,x,r,g);s,ld,diag=obj.statistics(x,r)
            self.assertTrue(np.all(s>=0));self.assertTrue(np.all(diag>0));self.assertTrue(np.isfinite(ld).all())
            self.assertEqual(obj.nbytes,obj.coeffs*8+(8 if k.startswith('conditional')else 0))
        with self.assertRaises(ValueError):obj.statistics(np.zeros((1,18)),np.zeros((1,12)))

    def test_predicted_region_has_no_target_access(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(6),12);x=rng.random((len(g),12));r=rng.normal(size=x.shape)
        shape=fit_shape('conditional_diag',x,r,g)
        cells,half,logv=shape.predicted_region(x,2.)
        scores,ld,diag=shape.statistics(x,r)
        np.testing.assert_array_equal(half,2*diag)
        self.assertTrue(np.all(half>0));self.assertTrue(np.isfinite(logv).all())
        with self.assertRaises(ValueError):shape.predicted_region(x,math.inf)

    def test_coverage_reports_support_condition_and_omitted(self):
        s=np.array([.5,2.,.5,3.]);g=np.array([0,0,1,1]);omit=np.array([False,True,False,True])
        self.assertEqual(coverage(s,g,1,omit)['known_group'],(2,2))
        self.assertEqual(coverage(s,g,1,omit)['all_group'],(0,2))
        r=coverage(s,g,1,omit,[True,False,True,False])
        self.assertIsNone(r['omitted_row']);self.assertEqual(r['omitted_accepted'],0);self.assertEqual(r['full_actor_accept'],0)
        np.testing.assert_allclose(nearest_distance([[0,0],[1,1]],[[0,0],[2,1]]),[0,1])

    def test_fit_point_cross_actor_and_source_only(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(120,12));g=np.repeat(np.arange(10),12)
        y=x@rng.normal(size=(12,12))+rng.normal(size=(120,12))*.001
        m,lam,oof,_=fit_cross(x,y,g)
        self.assertTrue(np.all(np.isfinite(oof)));self.assertLess(np.mean((oof-y)**2),np.mean(y*y)*.05)
        # Prediction accepts only source coordinates; target absent.
        p=predict(m,x[:2]);self.assertEqual(p.shape,(2,12));np.testing.assert_array_equal(p,predict(m,x[:2]))
