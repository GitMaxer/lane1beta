"""RFC-02 invariants: inference causality, unlabeled discovery and safe birth."""
from dataclasses import replace
import unittest
import numpy as np

from emergent_roles import (ActivityWindow, Pulse, PredictiveGeometry, RoleBank,
                            candidate_event, role_index, virtual_fiber_kernel)
from role_audit import generate, flatten, labels, match_mapping, evaluate


class EmergentRolesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=generate(17,180,"unit:train")
        cls.cal=generate(1017,80,"unit:cal")
        cls.test=generate(2017,70,"unit:test")
        cls.novel=generate(3017,70,"unit:birth",novel=True)
        cls.x,cls.y,cls.events,_=flatten(cls.train)
        cls.xc,cls.yc,cls.ec,cls.tc=flatten(cls.cal)
        cls.xt,cls.yt,_,cls.tt=flatten(cls.test)
        cls.xn,_,cls.en,cls.tn=flatten(cls.novel)
        cls.geometry=PredictiveGeometry.learn(cls.x,cls.y,energy=.90)
        cls.bank=RoleBank.fit(cls.geometry,cls.x,cls.events,cls.xc,cls.ec,
                             calibration_future=cls.yc,seed=17)

    def test_six_roles_without_given_cardinality(self):
        self.assertEqual(len(self.bank.prototypes),6)
        self.assertLess(self.geometry.rank,self.x.shape[1])
        m=match_mapping(self.tc,labels(self.bank,self.xc))
        r=evaluate(self.tt,labels(self.bank,self.xt),m)
        self.assertGreaterEqual(r["correct"],.90*r["rows"])
        self.assertLessEqual(r["wrong_accepted"],.02*r["rows"])

    def test_vary_role_count(self):
        for k in (3,8):
            rng=np.random.default_rng(k)
            basis=np.eye(k)
            def window(n,partition):
                x=np.tile(basis,(n,1))+rng.normal(0,.015,(n*k,k))
                y=np.tile(basis,(n,1))+rng.normal(0,.015,(n*k,k))
                return x,y,[f"{partition}:{i}" for i in range(n) for _ in range(k)]
            x,y,e=window(35,"a")
            c,d,f=window(20,"b")
            g=PredictiveGeometry.learn(x,y,energy=.99)
            bank=RoleBank.fit(g,x,e,c,f,calibration_future=d,seed=k)
            self.assertEqual(len(bank.prototypes),k)

    def test_predictive_gate_rejects_null(self):
        shuffled=PredictiveGeometry.learn(self.x,self.y[np.random.default_rng(42).permutation(len(self.y))])
        with self.assertRaisesRegex(ValueError,"predictive gain gate"):
            RoleBank.fit(shuffled,self.x,self.events,self.xc,self.ec,
                         calibration_future=self.yc)

    def test_independent_calibration_required(self):
        with self.assertRaisesRegex(ValueError,"independent future"):
            RoleBank.fit(self.geometry,self.x,self.events,self.xc,self.ec)
        with self.assertRaisesRegex(ValueError,"disjoint"):
            RoleBank.fit(self.geometry,self.x,self.events,self.xc,
                         [self.events[0]]*len(self.xc),calibration_future=self.yc)

    def test_no_predictive_signal(self):
        with self.assertRaisesRegex(ValueError,"no identifiable"):
            PredictiveGeometry.learn(self.x,np.ones_like(self.y))

    def test_permutation_equivariance(self):
        w=self.test[0].prefix
        order=np.asarray([4,1,3,5,0,2])
        perm=ActivityWindow(tuple(w.participants[i] for i in order),w.phases,
                            tuple(reversed(w.pulses)),w.local_state[order])
        # Counts can be summed in arbitrary order; no positions/IDs are features.
        np.testing.assert_allclose(perm.features(),w.features()[order])
        self.assertEqual(tuple(self.bank.predict(w.features())[i].role_id for i in order),
                         tuple(p.role_id for p in self.bank.predict(perm.features())))

    def test_inference_has_no_future_input(self):
        w=self.test[0]
        before=self.bank.predict(w.prefix.features())
        altered=replace(w,suffix=replace(w.suffix,local_state=w.suffix.local_state+1e4))
        self.assertEqual(before,self.bank.predict(altered.prefix.features()))
        self.assertEqual(self.bank.predict(self.geometry.x_mean[None,:])[0].reason,"no_direction")

    def test_fused_projection_matches_unfused(self):
        a=(self.xt-self.geometry.x_mean)/self.geometry.x_scale
        expected=a@self.geometry.predictor@self.geometry.basis
        expected/=np.maximum(np.linalg.norm(expected,axis=1,keepdims=True),1e-12)
        np.testing.assert_allclose(self.geometry.project(self.xt),expected,atol=1e-12,rtol=1e-12)

    def test_immutable_geometry_and_prototypes(self):
        for a in (self.geometry.predictor,self.geometry.basis,self.geometry.projection,self.bank.prototypes[0].center):
            with self.assertRaises(ValueError):
                a.setflags(write=True)

    def test_new_role_needs_proposal_and_confirmation(self):
        digest=self.bank.digest()
        grown=self.bank.extend(self.xn,self.en,seed=18)
        self.assertEqual(grown.version,self.bank.version+1)
        self.assertEqual(len(grown.prototypes),7)
        self.assertEqual(grown.lineage,self.bank.lineage)
        self.assertEqual(grown.role_ids[:6],self.bank.role_ids)
        self.assertTrue(all(a is b for a,b in zip(grown.prototypes,self.bank.prototypes)))
        self.assertEqual(digest,self.bank.digest())
        self.assertIs(grown.extend(self.xn,self.en),grown)
        np.testing.assert_array_equal(labels(grown,self.xt),labels(self.bank,self.xt))

    def test_duplicate_event_cannot_birth(self):
        n=len(self.novel[0].truth)
        x=np.tile(self.xn[:n],(60,1))
        self.assertIs(self.bank.extend(x,["one-event"]*len(x)),self.bank)
        # 12 unique proposal events, insufficient independent confirmation set.
        self.assertIs(self.bank.extend(self.xn[:n*12],self.en[:n*12]),self.bank)

    def test_bounded_roles(self):
        full=replace(self.bank,max_roles=len(self.bank.prototypes))
        self.assertIs(full.extend(self.xn,self.en),full)

    def test_novel_is_abstained_before_birth(self):
        new=self.tn=="relay"
        self.assertGreaterEqual(np.mean(labels(self.bank,self.xn)[new]=="ABSTAIN"),.90)

    def test_identical_traces_are_indistinguishable(self):
        # Information-theoretic negative control: hidden role names cannot be
        # recovered from identical observed past windows.
        a=self.xt[:1]
        p=self.bank.predict(np.repeat(a,2,axis=0))
        self.assertEqual(p[0],p[1])

    def test_invalid_pulses_and_unobserved_participant(self):
        w=self.test[0].prefix
        for bad in (Pulse(-1,w.participants[0],w.participants[1],1.),
                    Pulse(0,"missing",w.participants[1],1.),
                    Pulse(0,w.participants[0],w.participants[1],float("nan"))):
            with self.assertRaises(ValueError):
                replace(w,pulses=(bad,)).features()
        silent=replace(w,pulses=())
        self.assertIsNone(candidate_event(self.bank,"a","context","s",silent))

    def test_hypothesis_receipt_and_scope(self):
        for obs in self.test:
            event=candidate_event(self.bank,obs.event_id,obs.context,"synthetic",obs.prefix,
                                  polarity=-1,conditions=("before","condition"))
            if event: break
        self.assertIsNotNone(event)
        index=role_index(self.bank,dict(zip(obs.prefix.participants,obs.anchor_vectors)))
        digest=index.anchor_digest()
        index.add(event)
        self.assertEqual(index.exact(event.context,event.bindings,conditions=event.conditions),())
        self.assertEqual(index.exact("other",event.bindings,conditions=event.conditions,
                                    statuses=["geometric_candidate"]),())
        self.assertEqual(index.exact(event.context,event.bindings,conditions=event.conditions,
                                    statuses=["geometric_candidate"]),(event,))
        self.assertEqual(event.polarity,-1)
        self.assertEqual(index.anchor_digest(),digest)

    def test_continuous_role_fiber_without_moving_anchor(self):
        index=role_index(self.bank,{"a":[1,0,0],"b":[.8,.6,0]})
        digest=index.anchor_digest()
        a,b=self.bank.role_ids[:2]
        points=[(a,"a"),(b,"a"),(a,"b"),(b,"b")]
        k=np.asarray([[virtual_fiber_kernel(self.bank,index,p,q) for q in points] for p in points])
        np.testing.assert_allclose(np.diag(k),1,atol=1e-6)
        np.testing.assert_allclose(k,k.T,atol=1e-7)
        self.assertGreaterEqual(np.linalg.eigvalsh(k).min(),-1e-6)
        self.assertAlmostEqual(k[0,1],float(self.bank.prototypes[0].center@self.bank.prototypes[1].center),places=6)
        self.assertEqual(index.role_kernel(points[0],points[1]),0)
        self.assertEqual(digest,index.anchor_digest())


if __name__=="__main__":
    unittest.main()
