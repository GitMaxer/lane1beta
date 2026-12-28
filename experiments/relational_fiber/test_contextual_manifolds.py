"""RFC-03 metric invariants, evidence gates and RFC-01/02 interoperability."""
from dataclasses import replace
import unittest
import numpy as np

from contextual_manifolds import (Preferences, LowRankMetric, ContextAtlas, Chart,
    MetricView, Neuromodulation, fit_metric, rank_anchors, contextual_fiber_kernel)
from manifold_audit import world,true_metrics,batch,join,CUES,DIM
from emergent_roles import PredictiveGeometry,RoleBank,role_index
from role_audit import generate,flatten


class ManifoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed=17
        cls.truth,_=true_metrics(seed)
        _,vt=world(seed+10,"unit3:train")
        _,vc=world(seed+20,"unit3:cal")
        cls.index,cls.ve=world(seed+30,"unit3:test")
        cls.train=[batch(vt,cls.truth[j],CUES[j],1400,seed+100+j,f"unit3:train:{j}")[0] for j in range(2)]
        cls.cal=[batch(vc,cls.truth[j],CUES[j],500,seed+200+j,f"unit3:cal:{j}")[0] for j in range(2)]
        cls.atlas=ContextAtlas.learn(join(*cls.train,seed=seed),join(*cls.cal,seed=seed))
        _,vb=world(seed+40,"unit3:birth")
        _,vbc=world(seed+50,"unit3:birthcal")
        cls.ntrain=batch(vb,cls.truth[2],CUES[2],1400,seed+600,"unit3:newtrain")[0]
        cls.ncal=batch(vbc,cls.truth[2],CUES[2],500,seed+601,"unit3:newcal")[0]
        cls.bigger=cls.atlas.extend(cls.ntrain,cls.ncal)

    def test_role_chart_count_not_given(self):
        self.assertEqual(len(self.atlas.charts),2)
        self.assertTrue(all(1<=c.metric.rank<=4 for c in self.atlas.charts))
        self.assertEqual(len(self.bigger.charts),3)

    def test_positive_definite_bounds(self):
        for c in (CUES[0],CUES[1],np.array([.3,0.]),np.array([0.,.5]),CUES[2]):
            for h in (0.,.4,1.):
                view=self.bigger.view(c,Neuromodulation(h,1.))
                self.assertIsNotNone(view)
                eig=np.linalg.eigvalsh(view.dense())
                self.assertGreaterEqual(eig.min(),.2-1e-10)
                self.assertLessEqual(eig.max(),9.+1e-10)

    def test_low_rank_distance_matches_dense(self):
        v=self.atlas.view(np.array([.2,0.]))
        x=self.ve[:30]-self.ve[30:60]
        np.testing.assert_allclose(v.squared(x),np.einsum("ni,ij,nj->n",x,v.dense(),x),atol=1e-10)
        for c in v.charts:
            np.testing.assert_allclose(c.metric.squared(x),np.einsum("ni,ij,nj->n",x,c.metric.dense(),x),atol=1e-10)

    def test_fixed_context_triangle_inequality(self):
        v=self.atlas.view(np.array([.1,0.]))
        a,b,c=self.ve[:3]
        d=lambda u,w:np.sqrt(v.squared(u-w))
        self.assertLessEqual(d(a,c),d(a,b)+d(b,c)+1e-10)
        self.assertAlmostEqual(d(a,b),d(b,a),places=12)
        self.assertAlmostEqual(d(a,a),0.)

    def test_convex_interpolation(self):
        left,right=(min(self.atlas.charts,key=lambda x:np.linalg.norm(x.cue-c)) for c in CUES[:2])
        for t in (.1,.5,.9):
            c=(1-t)*left.cue+t*right.cue
            v=self.atlas.view(c)
            expected=(1-t)*left.metric.dense()+t*right.metric.dense()
            np.testing.assert_allclose(v.dense(),expected,atol=1e-9)
            self.assertAlmostEqual(sum(v.weights),1.)

    def test_bounded_interpolation_span(self):
        narrow=replace(self.atlas,max_span=.5)
        self.assertIsNone(narrow.view(np.array([0.,0.])))

    def test_unknown_context_abstention(self):
        self.assertIsNone(self.atlas.view(CUES[2]))
        self.assertIsNone(self.atlas.view(np.array([9.,0.])))
        self.assertEqual(rank_anchors(self.index,self.atlas,CUES[2],self.index.ids[0],
                                      self.index.ids[1:10]),())

    def test_neuromodulation_is_bounded_and_reversible(self):
        c=np.array([.1,0.])
        v=self.atlas.view(c);base=self.atlas.view(c,Neuromodulation(1.,0.))
        half=self.atlas.view(c,Neuromodulation(.5,1.))
        np.testing.assert_allclose(base.dense(),np.eye(DIM),atol=1e-10)
        np.testing.assert_allclose(half.dense(),.5*(np.eye(DIM)+v.dense()),atol=1e-10)
        self.assertEqual(base.active_rank,0)
        self.assertEqual(half.confidence_floor,float("inf"))
        for bad in (-.1,1.1,float("nan")):
            with self.assertRaises(ValueError):Neuromodulation(bad,1.)

    def test_arrays_immutable(self):
        for a in (self.atlas.charts[0].cue,self.atlas.charts[0].metric.axes,
                  self.atlas.charts[0].metric.delta,self.train[0].reference):
            with self.assertRaises(ValueError):a.setflags(write=True)

    def test_invalid_metric_and_inputs(self):
        for d in (-1.,8.1,float("nan")):
            with self.assertRaises(ValueError):LowRankMetric(np.eye(2)[:,:1],np.array([d]))
        with self.assertRaises(ValueError):LowRankMetric(np.ones((2,1)),np.array([1.]))
        with self.assertRaises(ValueError):self.atlas.view(np.array([float("nan"),0.]))
        with self.assertRaises(ValueError):self.atlas.view(np.array([0.,0.,0.]))
        with self.assertRaises(ValueError):self.atlas.view(np.array([1e300,0.]))

    def test_duplicate_and_overlapping_event_ids(self):
        b=self.train[0]
        with self.assertRaisesRegex(ValueError,"unique"):
            Preferences(b.cues,b.reference,b.preferred,b.alternative,("dup",)*len(b))
        with self.assertRaisesRegex(ValueError,"disjoint"):
            ContextAtlas.learn(b,b)

    def test_null_preference_cannot_promote(self):
        b,c=self.train[0],self.cal[0]
        b=replace(b,alternative=b.preferred)
        c=replace(c,alternative=c.preferred)
        self.assertIsNone(fit_metric(b,c)[0])
        with self.assertRaisesRegex(ValueError,"no independently supported"):
            ContextAtlas.learn(b,c)

    def test_birth_requires_independent_evidence_and_respects_budget(self):
        self.assertIs(self.atlas.extend(self.ntrain.subset(np.arange(20)),self.ncal),self.atlas)
        with self.assertRaisesRegex(ValueError,"disjoint"):
            self.atlas.extend(self.ntrain,self.ntrain)
        capped=replace(self.atlas,max_charts=2)
        self.assertIs(capped.extend(self.ntrain,self.ncal),capped)
        self.assertIs(self.bigger.extend(self.ntrain,self.ncal),self.bigger)

    def test_birth_preserves_pinned_old_charts(self):
        self.assertEqual(self.bigger.version,self.atlas.version+1)
        self.assertEqual(self.bigger.lineage,self.atlas.lineage)
        self.assertNotEqual(self.bigger.digest(),self.atlas.digest())
        for a,b in zip(self.atlas.charts,self.bigger.charts):
            self.assertIs(a,b)
            np.testing.assert_array_equal(self.atlas.pinned(a.chart_id).dense(),self.bigger.pinned(a.chart_id).dense())

    def test_index_ranking_never_rewrites_anchors_or_truth(self):
        digest=self.index.anchor_digest()
        q=self.index.ids[0];ids=self.index.ids[1:30]
        a=rank_anchors(self.index,self.atlas,CUES[0],q,ids,top_k=3)
        b=rank_anchors(self.index,self.atlas,CUES[0],q,reversed(ids),top_k=3)
        self.assertEqual(a,b)
        self.assertTrue(all(x.evidence=="geometric_candidate" for x in a))
        self.assertEqual(self.index.anchor_digest(),digest)
        self.assertEqual(self.index.exact("whatever",[("participant",a[0].identity)]),())

    def test_confidence_gate_single_or_unvalidated_modulator(self):
        q=self.index.ids[0]
        self.assertEqual(rank_anchors(self.index,self.atlas,CUES[0],q,self.index.ids[1:2],
                                     require_margin=True),())
        self.assertEqual(rank_anchors(self.index,self.atlas,CUES[0],q,self.index.ids[1:20],
                                     require_margin=True,modulation=Neuromodulation(.5,1.)),())

    def test_context_switch_changes_preference(self):
        a,b,s0=batch(self.ve,self.truth[0],CUES[0],300,102,"unit3:sw0",jitter=0)
        _,_,s1=batch(self.ve,self.truth[1],CUES[1],300,103,"unit3:sw1",triples=b,jitter=0)
        successes=0
        for i in np.flatnonzero(s0!=s1):
            q,p,n=(self.index.ids[j] for j in b[i])
            x=rank_anchors(self.index,self.atlas,CUES[0],q,[p,n],top_k=1)[0].identity
            y=rank_anchors(self.index,self.atlas,CUES[1],q,[p,n],top_k=1)[0].identity
            successes+=x==(p if s0[i] else n) and y==(p if s1[i] else n)
        self.assertGreater(successes,20)

    def test_local_refinement_and_replay_rollback(self):
        seed=17
        _,vr=world(seed+60,"u3:refresh");_,vrc=world(seed+70,"u3:refreshcal")
        _,vp=world(seed+80,"u3:replay")
        t=batch(vr,self.truth[0],CUES[0],2400,seed+700,"u3:new")[0]
        c=batch(vrc,self.truth[0],CUES[0],800,seed+701,"u3:cal")[0]
        r=batch(vp,self.truth[0],CUES[0],1000,seed+702,"u3:replay")[0]
        cid=min(self.atlas.charts,key=lambda c:np.linalg.norm(c.cue-CUES[0])).chart_id
        old=self.atlas.digest();pin=self.atlas.pinned(cid).dense()
        good=self.atlas.refine(cid,t,c,r)
        self.assertTrue(good.committed)
        self.assertEqual(good.atlas.version,self.atlas.version+1)
        self.assertEqual(next(x for x in good.atlas.charts if x.chart_id==cid).revision,1)
        self.assertEqual(good.atlas.refine(cid,t,c,r).reason,"reused_learning_evidence")
        for a,b in zip(self.atlas.charts,good.atlas.charts):
            if a.chart_id!=cid:self.assertIs(a,b)
        bad_t=batch(vr,self.truth[1],CUES[0],2400,seed+703,"u3:conflict")[0]
        bad_c=batch(vrc,self.truth[1],CUES[0],800,seed+704,"u3:conflictcal")[0]
        bad=self.atlas.refine(cid,bad_t,bad_c,r,eta=.45,max_delta=4.)
        self.assertFalse(bad.committed)
        self.assertEqual(bad.reason,"protected_replay")
        self.assertIs(bad.atlas,self.atlas)
        np.testing.assert_array_equal(pin,self.atlas.pinned(cid).dense())
        self.assertEqual(old,self.atlas.digest())

    def test_rfc02_fiber_kernel_matches_explicit_product(self):
        train=generate(17,180,"u3:roles:train");cal=generate(1017,80,"u3:roles:cal")
        x,y,e,_=flatten(train);xc,yc,ec,_=flatten(cal)
        geo=PredictiveGeometry.learn(x,y,energy=.90)
        bank=RoleBank.fit(geo,x,e,xc,ec,calibration_future=yc,seed=17)
        index=role_index(bank,{"a":self.ve[0],"b":self.ve[1]})
        digest=index.anchor_digest();bd=bank.digest()
        av=self.atlas.view(np.array([0.,0.]))
        rolemetric=LowRankMetric(np.eye(geo.rank)[:,:1],np.array([2.]))
        cv=MetricView((Chart("test-role",np.array([0.]),rolemetric,100,50,.2),),(1.,),1.,0.,"test")
        r,s=bank.role_ids[:2];left=(r,"a");right=(s,"b")
        actual=contextual_fiber_kernel(index,bank,av,left,right,cv)
        a=np.kron(index.anchor("a"),bank.prototypes[0].center)
        b=np.kron(index.anchor("b"),bank.prototypes[1].center)
        m=np.kron(av.dense(),cv.dense())
        expected=(a@m@b)/np.sqrt((a@m@a)*(b@m@b))
        self.assertAlmostEqual(actual,expected,places=10)
        self.assertEqual(digest,index.anchor_digest());self.assertEqual(bd,bank.digest())


if __name__=="__main__":
    unittest.main()
