"""Non-native robust contextual exceptions through the actual HKB reader."""
from dataclasses import replace
import unittest

import numpy as np

from .cross_space import align, extract
from .cross_space_robust import align_consensus, fit_consensus, project_consensus_current
from .test_cross_space import world


class RobustTests(unittest.TestCase):
    def test_exact_context_exception_retention_and_stale_guard(self):
        for d in (2,4,8):
            nfit=2*d+5
            ne=nfit//4
            body,specs,a,f,c,h,*_=world(13,width=d,nfit=nfit,fit_exceptions=ne,
                                          target_training_only=True)
            before=body.dumps()
            full=align(a,"left","right",fit_anchors=f,validation_anchors=c,
                       tolerance=.04)
            self.assertIsNone(full.candidate)
            robust=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c)
            self.assertEqual(robust.status,"candidate_only")
            m=robust.candidate
            self.assertEqual(set(m.withheld_fit_anchors),set(f[:ne]))
            p=project_consensus_current(body,a,m,h+(f[0],))
            self.assertEqual(p.status,"partially_admitted")
            self.assertEqual(p.points[-1].status,"withheld_fit_exception")
            self.assertFalse(p.points[-1].coordinate)
            self.assertFalse(p.points[-1].execution_permitted)
            truth=extract(body,(replace(specs[1],packets=specs[1].packets[nfit+3:]),))
            for k,point in zip(h,p.points[:-1],strict=True):
                np.testing.assert_allclose(point.coordinate,truth.region("right").point(k).coordinate,
                                           atol=1e-12)
                for q in f[:ne]:
                    self.assertTrue(set(a.region("left").point(q).pins)<=set(point.pins))
                    self.assertTrue(set(a.region("right").point(q).pins)<=set(point.pins))
                self.assertEqual(point.map_digest,m.digest)
            self.assertEqual(body.dumps(),before)
            # Even an excluded fit anchor influences the selection and must
            # retain provenance. Its removal stales the map, not silently
            # resurrects the excluded relation.
            body.revoke(a.region("left").point(f[0]).pins[0])
            self.assertEqual(project_consensus_current(body,a,m,h).status,"stale_hkb_regions")

    def test_pair_pruning_exact_numerical_parity(self):
        for seed in range(10,18):
            rng=np.random.default_rng(seed)
            x=rng.normal(size=(16,4))*.1
            r,_=np.linalg.qr(rng.normal(size=(4,4)))
            y=x@r+rng.normal(0,.003,x.shape)
            y[:4]+=.2
            on=fit_consensus(x,y,seed=seed,tolerance=.03,pair_bound=True)
            off=fit_consensus(x,y,seed=seed,tolerance=.03,pair_bound=False)
            self.assertEqual(on.status,off.status)
            self.assertEqual(on.members,off.members)
            self.assertEqual(on.matrix,off.matrix)
            self.assertEqual(on.translation,off.translation)
            self.assertEqual(on.residuals,off.residuals)
            self.assertEqual(on.hypotheses,off.hypotheses)
            self.assertEqual(on.solver_calls+on.pair_pruned,off.solver_calls)
            self.assertGreater(on.pair_pruned,0)

    def test_independent_validation_never_trimmed(self):
        body,specs,a,f,c,h,*_=world(22,width=4,nfit=13,fit_exceptions=3,
                                      contradiction=True)
        robust=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c)
        self.assertIsNotNone(robust.fit)
        self.assertEqual(robust.fit.status,"candidate_only")
        self.assertEqual(robust.status,"inconsistent_context_geometry")
        self.assertIsNone(robust.candidate)
        body,specs,a,f,c,h,*_=world(22,repeated_groups=True)
        self.assertEqual(align_consensus(a,"left","right",fit_anchors=f,
                         validation_anchors=c).status,"nonindependent_validation_groups")

    def test_budget_and_known_unqualified_support(self):
        b,s,a,f,c,h,*_=world(31,width=4,nfit=13,fit_exceptions=4)
        out=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c,
                            max_hypotheses=1,minimum_fraction=.95)
        self.assertIsNone(out.candidate)
        if out.fit is not None:
            self.assertLessEqual(out.fit.solver_calls,4)
        # 4 rows cannot support a full-rank affine chart of dimension 4.
        with self.assertRaises(ValueError):
            fit_consensus(np.eye(4),np.eye(4),max_hypotheses=64)

    def test_clean_fast_path_and_forged_map(self):
        body,specs,a,f,c,h,*_=world(17,width=4,nfit=13)
        m=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c)
        self.assertEqual(m.status,"candidate_only")
        self.assertEqual(m.fit.hypotheses,1)
        self.assertEqual(m.fit.solver_calls,2)
        self.assertFalse(m.candidate.withheld_fit_anchors)
        altered=replace(m.candidate,withheld_fit_anchors=(f[0],))
        self.assertEqual(project_consensus_current(body,a,altered,h).status,"unqualified_transform")
        b=project_consensus_current(body,a,m.candidate,h+("unknown",))
        self.assertEqual(b.status,"partially_admitted")
        self.assertEqual(b.points[-1].status,"unverified_source_anchor")


if __name__=="__main__":
    unittest.main()
