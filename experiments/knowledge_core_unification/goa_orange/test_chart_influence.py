"""Whole-group influence, CAL gating, actual HKB source-current locality."""
import unittest
from dataclasses import replace
import numpy as np
from .chart_influence import fit_influence,calibrate_gate,qualify_influence
from .cross_space import extract
from .cross_space_ranked import align_ranked,project_ranked_current
from .cross_space_influence import certify_influence_current,project_influence_current,retained_support
from .test_cross_space_ranked import rectangular_world
from .test_cross_space import witness

class NumericInfluenceTests(unittest.TestCase):
    def test_axis_diagonals_do_not_certify_whole_span(self):
        base=np.eye(2);fold=np.array([[1.,1.]])/np.sqrt(2)
        diag,span=retained_support(base,(fold,))
        np.testing.assert_allclose(diag,[.5,.5],atol=1e-14)
        self.assertAlmostEqual(span,0.)
        self.assertGreater(min(diag),.4);self.assertLess(span,.4)

    def test_whole_group_reference_and_gate(self):
        r=np.random.default_rng(42);g=np.repeat(np.arange(12),3)
        X=r.normal(size=(len(g),4));Y=X@r.normal(size=(4,3))+r.normal(size=(len(g),3))*.1
        ref=(np.r_[X,X[:3]],np.r_[Y,Y[:3]],np.r_[g,[99]*3])
        m=fit_influence(X,Y,g,task="wisdm",kind="rank",rank=2,scale_reference=ref)
        self.assertEqual(len(m.folds),12);self.assertIn(99,m.fit_groups)
        self.assertEqual(len(m.direction_support),2)
        q,sel=qualify_influence(m,"influence",X[:3],Y[:3],[99,50,51],
                                X[3:7],Y[3:7],range(100,104),tolerance=1.5,min_groups=3)
        self.assertEqual(q.status,"dependent_cal_or_held");self.assertFalse(sel.any())
        self.assertFalse(m.execution_permitted)

    def test_influence_high_leverage_point_and_repeat_vote(self):
        r=np.random.default_rng(7);g=np.repeat(np.arange(12),3)
        X=r.normal(size=(len(g),3))*.3;Y=X.copy()
        X[g==0,0]=4.;Y[g==0,0]=-4.
        q=np.array([[0.,0.,0.],[8.,0.,0.]])
        a=fit_influence(X,Y,g,task="wisdm",kind="full",rank=2)
        self.assertGreater(a.scores(q)["influence"][1],a.scores(q)["influence"][0])
        sel=g==0
        b=fit_influence(np.r_[X,X[sel],X[sel]],np.r_[Y,Y[sel],Y[sel]],np.r_[g,g[sel],g[sel]],task="wisdm",kind="full",rank=2)
        np.testing.assert_allclose(a.scores(q)["influence"],b.scores(q)["influence"],atol=1e-10)
        self.assertEqual(len(a.folds),len(b.folds))

    def test_calibration_tie_and_no_retry(self):
        g=np.arange(8);s=np.arange(8,dtype=float);e=np.r_[np.zeros(4),np.ones(4)*9]
        gate=calibrate_gate(s,e,g,tolerance=1.,min_groups=3,max_failure=.10)
        self.assertEqual(gate.threshold,3.);self.assertEqual(gate.selected_cal_rows,4)
        bad=calibrate_gate(np.ones(8),e,g,tolerance=1.,min_groups=3,max_failure=.10)
        self.assertEqual(bad.status,"cal_refused_no_retry");self.assertIsNone(bad.threshold)
        sparse=calibrate_gate(s,e,np.zeros(8),tolerance=1.,min_groups=3)
        self.assertEqual(sparse.status,"insufficient_independent_cal")

class HKBInfluenceTests(unittest.TestCase):
    def setup_world(self):
        b,s,a,f,c,h,x,y,data=rectangular_world(619,ds=6,dt=4,nfit=24,ncal=6,nhold=12,
            fit_cluster=2,low_intrinsic=True,noise=.008)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                        ranks=(1,2),tolerance=.08,min_cal_coverage=.20).candidate
        self.assertIsNotNone(m)
        cal=tuple(replace(r,packets=r.packets[30:35])for r in s)
        q=certify_influence_current(b,a,m,cal,h[:5])
        self.assertEqual(q.status,"calibrated_candidate_only")
        return b,s,a,m,f,c,h,x,y,data,cal,q.certificate

    def revise_source(self,b,s,x,data,i,delta):
        new=x[i].copy();new[0]+=delta
        for g in range(2):
            source,group=data["source",i,g]
            b.write(witness("source",f"source:{i}",f"entity{i:04d}",new,group,
                    labels=s[0].labels,source=source,revision=1),expected_prior=0)

    def test_source_revision_locality_and_current_cal(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world();before=b.dumps()
        old=project_influence_current(b,a,m,cert,h[5:7])
        self.assertEqual(old.status,"reliability_diagnostics_only")
        self.assertTrue(all(p.score is not None and not p.execution_permitted for p in old.points))
        self.assertEqual(b.dumps(),before)
        self.revise_source(b,s,x,data,41,.02)
        self.assertEqual(project_influence_current(b,a,m,cert,h[5:7]),old)
        self.revise_source(b,s,x,data,35,.025)
        stale=project_influence_current(b,a,m,cert,h[5:7])
        self.assertEqual(stale.points[0].status,"stale_projected_point")
        self.assertEqual(stale.points[1],old.points[1])
        fresh=extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))
        updated=project_influence_current(b,fresh,m,cert,h[5:7])
        self.assertNotEqual(updated.points[0].score,old.points[0].score)
        self.assertEqual(updated.points[1],old.points[1])
        self.assertEqual(updated.points[0].certificate_digest,cert.digest)
        self.revise_source(b,s,x,data,30,.02)
        self.assertEqual(project_ranked_current(b,fresh,m,(h[6],)).status,"candidate_only")
        self.assertEqual(project_influence_current(b,fresh,m,cert,(h[6],)).status,"stale_influence_cal")

    def test_conflict_and_support_revocation_no_reliability_override(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world()
        i=35;changed=x[i].copy();changed[0]+=.16
        for g in range(2):
            b.write(witness("source",f"source:{i}",f"entity{i:04d}",changed,
                            f"independent:conflict:{g}",labels=s[0].labels,source=f"conflict:{g}"))
        fresh=extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))
        self.assertNotIn(h[5],{p.anchor for p in fresh.region("source").points})
        out=project_influence_current(b,fresh,m,cert,h[5:7])
        self.assertIsNone(out.points[0].score)
        self.assertIsNotNone(out.points[1].score)
        b.revoke(a.region("source").point(f[0]).pins[0])
        stale=project_influence_current(b,fresh,m,cert,(h[6],))
        self.assertEqual(stale.status,"stale_support_hkb");self.assertFalse(stale.points)

    def test_cal_dependency_threshold_forgery_and_scoped_query(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world()
        p=project_influence_current(b,a,m,cert,(h[0],))
        self.assertEqual(p.points[0].status,"dependent_reliability_query")
        forged=replace(cert,gate=replace(cert.gate,threshold=cert.gate.threshold+1.))
        self.assertEqual(project_influence_current(b,a,m,forged,(h[5],)).status,"invalid_influence_certificate")
        q=certify_influence_current(b,a,m,cal,h[:5],min_direction_support=1.)
        self.assertEqual(q.status,"unstable_target_direction")
        # Current query atlas need not include separate influence-CAL
        # source packets; those are re-read from certificate scope.
        src=replace(s[0],packets=s[0].packets[:30]+(s[0].packets[35],))
        scoped=extract(b,(src,replace(s[1],packets=s[1].packets[:30])))
        self.assertEqual(project_influence_current(b,scoped,m,cert,(h[5],)).points,
                         project_influence_current(b,a,m,cert,(h[5],)).points)

    def test_shared_witness_group_is_not_new_cal_evidence(self):
        b,s,a,m,f,c,h,x,y,data,cal,cert=self.setup_world()
        i=30;shared=data["source",0,0][1]
        b.write(witness("source",f"source:{i}",f"entity{i:04d}",x[i],shared,
                        labels=s[0].labels,source="shared-fit-witness"))
        fresh=extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))
        self.assertIn(shared,{p[2]for p in fresh.region("source").point(h[0]).pins})
        q=certify_influence_current(b,fresh,m,cal,h[:5])
        self.assertEqual(q.status,"dependent_influence_cal")
        self.assertIsNone(q.certificate)
