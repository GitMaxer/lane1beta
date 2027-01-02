"""Exact partial chain coordinate conversions and explicit audit separation."""
import unittest
from dataclasses import replace
import numpy as np
from .reduced_rank_interspace import RankMap
from .benchmark_wisdm_chain_complement import Hop,chain_geometry,predict_chain,audit_leakage,prepare_predictions

def hops():
    P1=np.eye(3)[:,:2];Q1=np.eye(3)[:2]
    h1=Hop(RankMap(P1,Q1,np.array([.1,.2,.3]),"ridge",2,.1),np.array([.2,.3,.4]),np.array([1.,2.,3.]),
           np.array([3.,4.,5.]),np.array([2.,3.,4.]),(1,2,3),np.eye(2),1.,0.)
    # First downstream direction known; second requires unknown e3.
    P2=np.eye(3)[:,[0,2]];Q2=np.eye(3)[:2]
    h2=Hop(RankMap(P2,Q2,np.array([.5,.4,.3]),"ridge",2,.1),np.array([1.,3.,2.]),np.array([1.,2.,1.]),
           np.zeros(3),np.ones(3),(4,5,6),np.eye(2),1.,0.)
    return h1,h2

class ChainComplementTests(unittest.TestCase):
    def test_exact_null_affine_conversion_and_unknown_audit(self):
        h1,h2=hops();g=chain_geometry(h1,h2)
        self.assertEqual(g.exact_rank,1)
        x=np.array([[.4,.7,.2],[.1,.2,.3]])
        p=predict_chain(h1,h2,g,x);u=p["known_intermediate"]
        mid=(u@g.R1+h1.model.origin+np.array([0.,0.,99.]))*h1.ys+h1.ym
        audit=audit_leakage(h1,h2,g,x,mid,p)
        np.testing.assert_allclose(audit["known_effect"],0.,atol=1e-12)
        self.assertGreater(np.max(abs(audit["unknown_effect"])),100.)
        self.assertLess(audit["null_effect_residual"],1e-12)
        np.testing.assert_allclose(p["exact_overlap"],audit["oracle"]@g.null_coeff,atol=1e-12)
        self.assertEqual(p["exact_overlap"].shape[1],1)

    def test_near_null_not_exact(self):
        h1,h2=hops();P=np.array([[1.],[0.],[1e-8]]);Q=np.eye(3)[:1]
        h2=replace(h2,model=RankMap(P,Q,h2.model.origin,"ridge",1,.1),stable_coeff=np.eye(1))
        g=chain_geometry(h1,h2)
        self.assertEqual(g.exact_rank,0)
        self.assertGreater(g.singular_values[0],g.null_tolerance)

    def test_exact_non_axis_cancellation_and_stable_restriction(self):
        h1,h2=hops();P=np.array([[1.,0.],[0.,1.],[1.,1.]])
        h2=replace(h2,model=RankMap(P,h2.model.Q,h2.model.origin,"ridge",2,.1))
        g=chain_geometry(h1,h2);self.assertEqual(g.exact_rank,1)
        self.assertLess(np.linalg.norm(g.leakage@g.null_coeff),1e-12)
        self.assertTrue(np.all(abs(g.null_coeff[:,0])>.5))
        # Losing one represented intermediate direction cannot add factual
        # exact output directions. The original cancellation no longer
        # suffices because the second column also leaks along e2.
        h1=replace(h1,stable_coeff=np.array([[1.],[0.]]))
        gs=chain_geometry(h1,h2,stable=True);self.assertEqual(gs.exact_rank,0)

    def test_group_dependency_and_held_data_excluded(self):
        h1,h2=hops()
        with self.assertRaises(ValueError):chain_geometry(h1,replace(h2,fit_groups=(3,4,5)))
        with self.assertRaises(ValueError):prepare_predictions({"held_mid":np.eye(3)}, {})
        with self.assertRaises(ValueError):prepare_predictions({"held_y":np.eye(3)}, {})
