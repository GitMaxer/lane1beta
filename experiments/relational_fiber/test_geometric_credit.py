"""RFC12 safety, address geometry, distillation and composite persistence."""
import json
from hashlib import sha256
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch
import numpy as np
from affordance_audit import make_world,dataset
from planning_audit import learn,measured
from predictive_affordance import AffordanceBank
from experience_acquisition import ExperienceSession
from mission_foraging import PersistentContextLearner,OutcomeMemory,RiskSnapshot
from recurrent_planning import EvidenceLedger,GeometricPlanner,SearchBudget,Feedback,EdgeReceipt
from event_epistemic import DeferredEventPlanner
from geometric_credit import (RoleGeometry,RoleFiber,FiberMemory,FiberSnapshot,GeometryCreditPlanner,
                              _posterior,_group,route_code,_unit,_dot)
from credit_checkpoint import credit_bytes,restore_credit,save_credit,_json


class GeometryCreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.frame,cls.bank=learn(101)
        parts=[dataset(101,310+100*i,n,"rfc12-test:"+str(i),cls.m,cls.u,cls.frame,cls.bank)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.bank,*parts,min_bin=8,min_worlds=2)

    def setUp(self):
        self.c,self.hidden,self.cue,_=make_world(101,91000,"rfc12-test",self.m,self.u,self.frame,self.bank)
        self.L=PersistentContextLearner(self.bank,self.seed);self.M=OutcomeMemory();self.F=FiberMemory(self.bank.snapshot)

    def begin(self):
        l=EvidenceLedger(self.c);t=self.L.begin(self.c,l,self.cue);s=self.M.begin(t,l);f=self.F.begin(t,l)
        return l,t,s,f

    def templates(self):
        return PersistentContextLearner(self.bank,self.seed),OutcomeMemory()

    def two_step(self,l):
        g=GeometricPlanner(self.c)
        for a in self.c.ids:
            for z in self.c.ids:
                r=g.search(l,a,z,alternatives=1)
                if r.hypotheses and len(r.hypotheses[0].edges)==2 and r.hypotheses[0].integration.prefix==2:
                    return a,z,r.hypotheses[0]
        self.fail("no nominal two-step path")

    def recall_fixture(self,l,t):
        a,z,p=self.two_step(l);rc=route_code(t,a,z);goal=_unit(self.c.anchor(z))
        key=("route",rc[0],0,0)+p.relations
        v=rc[1:]+tuple(q for e in p.edges for q in (
            _dot(_unit(self.c.anchor(e.source)),_unit(self.c.anchor(e.destination))),
            _dot(_unit(self.c.anchor(e.source)),goal),_dot(_unit(self.c.anchor(e.destination)),goal)))
        fib=FiberSnapshot(MappingProxyType({key:(v,v,v,v)}),MappingProxyType({rc[0]:(key,)}),1)
        return a,z,p,key,v,fib

    def test_role_geometry_rotation_and_order(self):
        roles={"agent":np.array([1.,0.,0.]),"action":np.array([0.,1.,0.]),
               "patient":np.array([1.,1.,0.]),"context":np.array([0.,0.,1.])}
        pairs=(("agent","patient"),("action","patient"),("agent","context"))
        g=RoleGeometry.encode(roles,pairs)
        q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        h=RoleGeometry.encode({k:v@q for k,v in roles.items()},pairs)
        self.assertEqual(g.roles,h.roles);np.testing.assert_allclose(g.values,h.values)
        self.assertEqual(len(g.values),len(pairs))
        self.assertEqual(g.address(),h.address())
        self.assertEqual(len(g.address(pairs=pairs[:1])),1)
        with self.assertRaises(ValueError):g.address(pairs=(("agent","undefined"),))
        a=RoleFiber.encode("push",roles["agent"],roles["action"],roles["agent"])
        b=RoleFiber.encode("push",roles["action"],roles["agent"],roles["agent"])
        self.assertNotEqual(a.address,b.address)
        self.assertAlmostEqual(a.displacement,-b.displacement)
        self.assertNotEqual(a.address,RoleFiber.encode("pull",roles["agent"],roles["action"],roles["agent"]).address)

    def test_sparse_world_balance_and_attribute_query(self):
        k=RoleFiber("A",.5,.25,-.25)
        grouped=_group([(k.address,(1.,1.,0.,.1,1.))]*10+[(k.address,(0.,0.,0.,.3,1.))])
        self.assertAlmostEqual(grouped[k.address][0],10/11)
        rows=((1.,1.,0.,.1,1.),(0.,1.,1.,.4,1.),(1.,1.,0.,.1,1.),(1.,1.,0.,.2,1.))
        f=FiberSnapshot({k.address:rows},{},4);e=f.estimate(k,.5)
        self.assertEqual(e.worlds,4);self.assertEqual(e.address,k.address)
        self.assertAlmostEqual(e.available,1.);self.assertAlmostEqual(e.redirect,.25)
        self.assertAlmostEqual(e.error,.2);self.assertAlmostEqual(e.energy,1.)
        self.assertGreater(e.nominal,.5);self.assertGreater(e.uncertainty,0.)
        self.assertIsNone(FiberSnapshot({k.address:rows[:3]},{},3).estimate(k,.5))
        self.assertAlmostEqual(_posterior([1,0],.5)[0],.5)

    def test_memory_route_rebind_and_no_ledger_mutation(self):
        l,t,s,_=self.begin();a,z,p,key,v,fib=self.recall_fixture(l,t)
        planner=GeometryCreditPlanner(self.c,t,s,fib,route=True,max_events=0)
        with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
            r=planner.search(l,a,z,alternatives=1)
        self.assertEqual(planner.route_hits,1);self.assertEqual(r.hypotheses[0].relations,p.relations)
        self.assertEqual(r.hypotheses[0].integration.prefix,2);self.assertEqual(r.hypotheses[0].unknown,2)
        self.assertEqual(l.version,0);self.assertEqual(l.receipts,())
        self.assertEqual(r.expansions,2);self.assertGreater(r.integration_macs,0)
        self.assertGreater(r.potential_scans,0)

    def test_route_blocked_or_bad_signature_or_tight_budget_abstains(self):
        l,t,s,_=self.begin();a,z,p,key,v,fib=self.recall_fixture(l,t)
        for bad,budget in ((False,SearchBudget(max_integration_macs=0)),(True,SearchBudget())):
            sig=tuple(v[:2])+tuple(-1. for _ in v[2:]) if bad else v
            f=FiberSnapshot({key:(sig,)*4},fib.routes,1)
            planner=GeometryCreditPlanner(self.c,t,s,f,route=True,max_events=0)
            with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
                r=planner.search(l,a,z,alternatives=1,budget=budget)
            self.assertEqual(planner.route_hits,0)
            self.assertLessEqual(r.integration_macs,budget.max_integration_macs)
            self.assertLessEqual(r.expansions,budget.max_expansions)
        e=p.edges[0]
        l.record(EdgeReceipt(self.c.scope,"blocked-event","test",e.source,e.relation,e.source,"blocked",
                             kind="independent_inspection"))
        planner=GeometryCreditPlanner(self.c,t,s,fib,route=True,max_events=0)
        with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
            r=planner.search(l,a,z,alternatives=1)
        self.assertEqual(planner.route_hits,0)
        self.assertTrue(all(not h.edges or h.edges[0].relation!=e.relation for h in r.hypotheses))

    def test_disabled_controls_exact_rfc11_policy(self):
        l,t,s,f=self.begin();a,z,_=self.two_step(l)
        p=GeometryCreditPlanner(self.c,t,s,f,credit=False,route=False,link=False)
        q=DeferredEventPlanner(self.c,t,s)
        self.assertEqual(p.search(l,a,z,alternatives=1),q.search(l,a,z,alternatives=1))

    def test_only_actual_feedback_consolidates_and_checkpoint_roundtrip(self):
        l,t,s,f=self.begin();a,z,p=self.two_step(l)
        planner=GeometryCreditPlanner(self.c,t,s,f,credit=False,route=False,link=False,max_events=0)
        rng=np.random.default_rng(42)
        session=ExperienceSession(planner,l,measured(self.c,a,rng,"start"),z,t,rng=rng,
                                  max_extra_attempts=0,max_attempts=8,max_energy=8.,allow_probe=True)
        with self.assertRaises(ValueError):credit_bytes(self.L,self.M,self.F)
        for i in range(9):
            d=session.decide()
            if d.request is None:break
            q=d.request
            self.assertIsNotNone(q.expected)
            session.accept(Feedback(q.request_id,q.relation,q.source,"traversed",
                                    measured(self.c,q.expected,rng,f"observed:{i}")))
        self.assertEqual(session.node,z);self.assertIsNotNone(session.goal_attempts)
        r=self.F.finish(session,planner)
        self.assertGreater(r["fiber_rows"],0);self.assertEqual(r["credit_labels"],0)
        self.assertTrue(any(k[0]=="route" for k in self.F.batches[-1]))
        self.M.finish(session);self.L.finish(l)
        blob,digest=credit_bytes(self.L,self.M,self.F)
        L,M,F,check=restore_credit(blob,*self.templates(),expected_digest=digest,min_revision=1)
        self.assertEqual(check,digest);self.assertEqual(credit_bytes(L,M,F),(blob,digest))
        with self.assertRaises(ValueError):F.begin(t,l)
        with self.assertRaises(ValueError):restore_credit(blob,*self.templates(),min_revision=2)
        bad=json.loads(blob);bad["payload"]["batches"][0][0][0]=["unknown"]
        bad["sha256"]=sha256(_json(bad["payload"])).hexdigest()
        with self.assertRaises(ValueError):restore_credit(_json(bad),*self.templates())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"credit.json";self.assertEqual(save_credit(path,L,M,F),(digest,len(blob)))
            self.assertEqual(path.read_bytes(),blob)

    def test_prequential_residual_promotion_and_abstention(self):
        code=RoleFiber("A",.5,.25,-.25)
        key=("residual","A",1,0,2,1)
        # No support or negative shadow gain cannot deploy.
        for rows in ((),((.2,-.01),)*12,((.2,.03),)*7):
            f=FiberSnapshot({key:rows},{},len(rows))
            self.assertFalse(f.residuals(code,.6,True)[0][3])
        f=FiberSnapshot({key:((.2,.03),)*12},{},12)
        k,q,n,ok=f.residuals(code,.6,True)[0]
        self.assertEqual(k,key);self.assertEqual(n,12);self.assertTrue(ok)
        self.assertGreater(q,.6);self.assertLessEqual(q,.75)
        # Predictor support/probability is part of the address.
        self.assertFalse(f.residuals(code,.6,False)[0][3])
        self.assertFalse(f.residuals(code,.2,True)[0][3])

    def test_credit_is_not_physical_probability(self):
        k=("compute","A",0,1,1)
        f=FiberSnapshot({("compute_global",):((0.,2.),)*12,("compute_parent","A"):((0.,2.),)*6,
                         ("compute_action","A",0,1,1):((1.,),)*12},{},18)
        p,prior,n,cost=f.credit(k)
        self.assertLess(p,.15);self.assertEqual(n,6);self.assertGreater(cost,1.)
        self.assertNotEqual(p,1.) # action feedback does not inflate computational switch credit
