import copy
import json
import unittest
import numpy as np

from compositional_routing import CompositionalRouter,restore,MAX_ROUTES,BEAM_WIDTH,SHOCK_ALPHA_CAP
from routing_audit import make_fit,one_path,ACTIONS
from semantic_operators import Observation,restore as restore_bank
from semantic_genome import digest
from semantic_atlas import _json


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame,cls.w,cls.matrices,cls.bank,_,_,_=make_fit(2203)
        cls.blob,cls.h=cls.bank.checkpoint()
        cls.rng=np.random.default_rng(3117)

    def fresh(self,policy="fast_guard"):
        return CompositionalRouter(self.blob,bank_digest=self.h,frame_id=self.frame.id,policy=policy)

    def case(self,i=0):
        _,a,h,_,x,y=one_path(self.rng,self.w,self.matrices,i)
        return a,h,x,y

    def test_bounded_four_groups_and_repeated_occurrences(self):
        m=self.fresh();a,h,x,y=self.case(2);t=m.issue(x,a,h);r=m.observe(t,y)
        self.assertEqual(len(r["comparisons"]),4)
        self.assertEqual(r["credit_updates"],32)
        self.assertLessEqual(r["route_count"],MAX_ROUTES)
        self.assertEqual(r["theoretical_assignments"],16)
        self.assertLess(r["prefix_calls"],r["naive_calls"])
        for path,_,_ in r["candidates"]:
            for k in ACTIONS:self.assertEqual(len({v for b,v in zip(a,path) if b==k}),1)
        self.assertEqual(m._bank.checkpoint(),(self.blob,self.h))

    def test_six_group_scale_bound(self):
        bank=restore_bank(self.blob,expected_digest=self.h,frame_id=self.frame.id)
        for action,prior in (("e","a"),("f","b")):
            for M in self.matrices[prior]:
                self.assertTrue(bank.fit(action,*self.w.pairs(M,n=32))["accepted"])
        b,h=bank.checkpoint()
        m=CompositionalRouter(b,bank_digest=h,frame_id=self.frame.id)
        actions=("a","b","c","d","e","f")
        mats={**self.matrices,"e":self.matrices["a"],"f":self.matrices["b"]}
        x,y=self.w.path(actions,{a:mats[a][0] for a in actions},n=24)
        rec=m.observe(m.issue(x,actions,tuple((a,1.,None) for a in actions)),y)
        self.assertEqual(rec["theoretical_assignments"],64)
        self.assertLessEqual(rec["route_count"],10)
        self.assertLessEqual(rec["expansions"],1*2+2*2+4*2*4)
        self.assertEqual(len(rec["comparisons"]),6)

    def test_same_prior_prediction_and_no_future(self):
        m=self.fresh();n=self.fresh();a,h,x,y=self.case()
        t=m.issue(x,a,h);u=n.issue(x,a,h)
        self.assertTrue(np.array_equal(t.prediction,u.prediction))
        self.assertEqual(t.alpha,0.)
        self.assertEqual(m.credit,{})
        m.observe(t,y)
        self.assertEqual(n.credit,{})
        self.assertNotEqual(m.credit,{})

    def test_multi_action_mixture_not_mean_matrix(self):
        m=self.fresh("beam");a,h,x,y=self.case()
        t=m.issue(x,a,h)
        self.assertGreater(len(t.weights),1)
        self.assertAlmostEqual(sum(w for _,w in t.weights),1.)
        by={p:v for p,s,v,r in t.candidates}
        np.testing.assert_array_equal(t.raw,sum(w*by[p] for p,w in t.weights))
        m.observe(t,y)

    def test_route_checkpoint_replay(self):
        m=self.fresh();a,h,x,y=self.case()
        m.observe(m.issue(x,a,h),y)
        b,k=m.checkpoint()
        n=restore(b,expected_digest=k,bank_digest=self.h,frame_id=self.frame.id)
        self.assertEqual(n.checkpoint(),(b,k))
        a,h,x,y=self.case(1)
        t=m.issue(x,a,h);u=n.issue(x,a,h)
        np.testing.assert_array_equal(t.prediction,u.prediction)
        self.assertEqual(m.observe(t,y),n.observe(u,y))

    def test_rehashed_falsified_receipt_fails(self):
        m=self.fresh();a,h,x,y=self.case()
        m.observe(m.issue(x,a,h),y);b,k=m.checkpoint()
        p=json.loads(b)["payload"];p["journal"][0]["receipt"]["loss"]+=1
        z=digest(p)
        with self.assertRaises(ValueError):
            restore(_json(dict(payload=p,sha256=z)),expected_digest=z,bank_digest=self.h,frame_id=self.frame.id)

    def test_external_bank_frame_pin(self):
        m=self.fresh();b,k=m.checkpoint()
        with self.assertRaises(ValueError):
            restore(b,expected_digest=k,bank_digest="0"*64,frame_id=self.frame.id)
        with self.assertRaises(ValueError):
            restore(b,expected_digest=k,bank_digest=self.h,frame_id="0"*64)

    def test_duplicate_source_and_world_rejected(self):
        m=self.fresh();a,h,x,y=self.case()
        m.observe(m.issue(x,a,h),y)
        with self.assertRaises(ValueError):m.issue(x,a,h)
        z=Observation(x.frame,"fresh-world",x.events,x.geometry,x.values)
        with self.assertRaises(ValueError):m.issue(z,a,h)

    def test_invalid_terminal_and_copied_ticket_atomic(self):
        m=self.fresh();a,h,x,y=self.case();t=m.issue(x,a,h)
        bad=Observation(y.frame,"bad",y.events,y.geometry,y.values)
        with self.assertRaises(ValueError):m.observe(copy.copy(t),y)
        with self.assertRaises(ValueError):m.observe(t,bad)
        self.assertEqual(m.credit,{})
        self.assertEqual(m.history,[])
        m.observe(t,y)

    def test_live_checkpoint_rejected(self):
        m=self.fresh();a,h,x,y=self.case();t=m.issue(x,a,h)
        with self.assertRaises(ValueError):m.checkpoint()
        with self.assertRaises(ValueError):m.issue(x,a,h)
        m.observe(t,y)

    def test_invalid_hints_rejected(self):
        a,h,x,y=self.case();m=self.fresh()
        for bad in (h[:-1],tuple(reversed(h)),((h[0][0],float("nan"),None),)+h[1:]):
            with self.assertRaises(ValueError):m.issue(x,a,bad)
        self.assertIsNone(m.pending)
        self.assertEqual(m.history,[])

    def test_fast_guard_prior_hazard_veto_and_recovery(self):
        # Controlled actual endpoint alignment, not manually edited
        # controller stats. First collect useful closed predictions.
        m=self.fresh()
        for i in range(12):
            a,h,x,_=self.case();t=m.issue(x,a,h)
            y=Observation(x.frame,x.world,x.events,x.geometry,t.raw)
            m.observe(t,y)
        a,h,x,_=self.case();t=m.issue(x,a,h)
        self.assertGreater(t.alpha,0.)
        self.assertLessEqual(t.alpha,SHOCK_ALPHA_CAP)
        # Abrupt opposite endpoint. Veto must only act on later issue.
        y=Observation(x.frame,x.world,x.events,x.geometry,2*x.values-t.raw)
        rec=m.observe(t,y);self.assertEqual(rec["veto_next"],3)
        a,h,x,_=self.case();u=m.issue(x,a,h);self.assertEqual(u.alpha,0.)
        m.observe(u,Observation(x.frame,x.world,x.events,x.geometry,u.raw))
        self.assertEqual(m.veto,2)

    def test_risk_abstention_no_invalid_credit(self):
        m=self.fresh();a,h,x,_=self.case(2)
        # Deterministic near-boundary state: every learned transition may
        # exceed the safety box. Invalid routes are never credited.
        x=Observation(x.frame,x.world,x.events,x.geometry,np.full(x.values.shape,7.99))
        t=m.issue(x,a,h)
        y=Observation(x.frame,x.world,x.events,x.geometry,x.values)
        r=m.observe(t,y)
        valid={p for p,v,_ in r["candidates"] if v is not None}
        self.assertTrue(any(v is None for p,v,_ in r["candidates"]))
        if r["primary"] not in valid:self.assertEqual(len(r["comparisons"]),0)
        self.assertEqual(r["loss"],0.)

if __name__=="__main__":
    unittest.main()
