"""Stable arbitrary subspace selection and actual current HKB proof."""
import unittest
from dataclasses import replace
import numpy as np
from .stable_subspace import select_stable_subspace,fixed_subspace,common_support,worst_support,canonical_rows
from .cross_space import extract
from .cross_space_ranked import align_ranked,project_ranked_current
from .cross_space_stable_subspace import certify_stable_current,project_stable_current
from .test_cross_space_ranked import rectangular_world
from .test_cross_space import witness

class SubspaceTests(unittest.TestCase):
    def test_exact_angular_envelope_beats_fixed_axes_and_rotation_invariant(self):
        q=np.eye(2);angles=np.array([.60,.90,.75])
        folds=tuple(np.array([[np.cos(a),np.sin(a)]])for a in angles)
        r=select_stable_subspace(q,folds,threshold=.80)
        self.assertEqual(r.rank,1);self.assertEqual(r.rank_upper_bound,1)
        self.assertTrue(r.optimal_rank_certified)
        self.assertAlmostEqual(r.worst_principal_support,np.cos(.15)**2,places=12)
        self.assertLess(fixed_subspace(q,folds,1,method="prefix").worst_principal_support,.80)
        self.assertLess(fixed_subspace(q,folds,1,method="axis").worst_principal_support,.80)
        # Reparameterizing base rows does not alter unique maximin
        # physical direction; fold signs do not create evidence.
        U=np.array([[.6,.8],[-.8,.6]])
        b=select_stable_subspace(U@q,tuple(-v for v in folds),threshold=.80)
        np.testing.assert_allclose(r.target_basis.T@r.target_basis,b.target_basis.T@b.target_basis,atol=1e-12)
        self.assertEqual(r.digest,select_stable_subspace(q,folds,threshold=.80).digest)
        self.assertEqual(r.unknown_target_rank,1)
        with self.assertRaises(ValueError):r.target_basis[0,0]=1.

    def test_exact_no_feasible_angular_direction(self):
        q=np.eye(2);folds=(q[:1],q[1:])
        r=select_stable_subspace(q,folds,threshold=.80)
        self.assertEqual(r.rank,0);self.assertEqual(r.rank_upper_bound,0)
        self.assertTrue(r.optimal_rank_certified)
        self.assertEqual(r.unknown_target_rank,2)

    def test_general_rank_bound_and_canonical_projector(self):
        q=np.eye(4);a=np.array([1.,1.,0.,0.])/np.sqrt(2);b=np.array([0.,0.,1.,0.])
        folds=(np.stack([a,b]),np.stack([-a,b]),np.stack([b,a]))
        r=select_stable_subspace(q,folds,threshold=.80)
        self.assertEqual(r.rank,2);self.assertEqual(r.rank_upper_bound,2)
        self.assertTrue(r.optimal_rank_certified)
        self.assertGreater(r.worst_principal_support,.999999)
        self.assertLess(fixed_subspace(q,folds,2,method="axis").worst_principal_support,.80)
        P=np.outer(a,a)+np.outer(b,b)
        np.testing.assert_allclose(r.target_basis,canonical_rows(P,2),atol=1e-12)

    def test_whole_span_and_guard_boundary(self):
        q=np.eye(3);folds=(q,q*np.array([1.,-1.,1.])[:,None])
        r=select_stable_subspace(q,folds,threshold=.80)
        self.assertEqual(r.rank,3);self.assertEqual(r.method,"whole_span")
        self.assertEqual(r.unknown_target_rank,0)
        with self.assertRaises(ValueError):select_stable_subspace(q,(q,q*2),threshold=.80)

class HKBStableTests(unittest.TestCase):
    def setup_world(self):
        b,s,a,f,c,h,x,y,data=rectangular_world(619,ds=6,dt=4,nfit=24,ncal=6,nhold=12,
            fit_cluster=2,low_intrinsic=True,noise=.008)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                        ranks=(1,2),tolerance=.08,min_cal_coverage=.20).candidate
        cal=tuple(replace(r,packets=r.packets[30:35])for r in s)
        p=certify_stable_current(b,a,m,cal,h[:5])
        self.assertEqual(p.status,"stable_partial_candidate_only")
        return b,s,a,m,f,c,h,x,y,data,cal,p.certificate

    def revise_source(self,b,s,x,data,i,delta):
        new=x[i].copy();new[0]+=delta
        for g in range(2):
            source,group=data["source",i,g]
            b.write(witness("source",f"source:{i}",f"entity{i:04d}",new,group,
                    labels=s[0].labels,source=source,revision=1),expected_prior=0)

    def test_exact_stable_projection_and_unknown_complement(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world();before=b.dumps()
        base=project_ranked_current(b,a,m,h[5:7]);out=project_stable_current(b,a,m,cert,h[5:7])
        self.assertEqual(out.status,"stable_diagnostics_only")
        for p,q in zip(base.points,out.points):
            np.testing.assert_array_equal(q.stable_coordinates,np.asarray(p.overlap_coordinates)@cert.subspace.coefficients)
            self.assertEqual(q.unknown_target_rank,m.map.Q.shape[1]-cert.subspace.rank)
            self.assertFalse(hasattr(q,"approximate_full"));self.assertFalse(hasattr(q,"coordinate"))
            self.assertFalse(q.execution_permitted)
            self.assertTrue(set(p.pins)<=set(q.pins))
            self.assertTrue({v for r in cert.cal_atlas.regions for v in r.pins}<=set(q.pins))
        self.assertEqual(b.dumps(),before)
        second=certify_stable_current(b,a,m,cal,h[:5]).certificate
        self.assertEqual(cert.digest,second.digest)

    def test_forgery_dependency_and_source_locality(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world()
        old=project_stable_current(b,a,m,cert,h[5:7])
        forged=replace(cert,cal_overlap_max=cert.cal_overlap_max+1.)
        self.assertEqual(project_stable_current(b,a,m,forged,(h[5],)).status,"invalid_stable_certificate")
        self.assertEqual(project_stable_current(b,a,m,cert,(h[0],)).points[0].status,"dependent_stable_query")
        self.revise_source(b,s,x,data,41,.02)
        self.assertEqual(project_stable_current(b,a,m,cert,h[5:7]),old)
        self.revise_source(b,s,x,data,35,.025)
        stale=project_stable_current(b,a,m,cert,h[5:7])
        self.assertEqual(stale.points[0].status,"stale_projected_point");self.assertEqual(stale.points[1],old.points[1])
        fresh=extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))
        updated=project_stable_current(b,fresh,m,cert,h[5:7])
        self.assertEqual(updated.points[1],old.points[1])
        self.assertNotEqual(updated.points[0].stable_coordinates,old.points[0].stable_coordinates)
        self.revise_source(b,s,x,data,30,.02)
        self.assertEqual(project_stable_current(b,fresh,m,cert,(h[6],)).status,"stale_stable_cal")
        b.revoke(a.region("source").point(f[0]).pins[0])
        self.assertEqual(project_stable_current(b,fresh,m,cert,(h[6],)).status,"stale_support_hkb")
