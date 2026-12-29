"""RFC10 deterministic regression and mechanism tests."""
from dataclasses import replace
from types import MappingProxyType
from unittest.mock import patch
import unittest
import numpy as np
from affordance_audit import dataset, make_world
from planning_audit import learn, measured
from predictive_affordance import AffordanceBank
from context_memory import ContextEngram
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from mission_foraging import MissionForagingPlanner, PersistentContextLearner, OutcomeMemory, RiskSnapshot, _bin, _prob
from recurrent_planning import (EvidenceLedger, EdgeReceipt, Feedback, PlanEdge, PathHypothesis,
                                SearchResult, IntegratedPath)


class MissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(19)
        parts=[dataset(19,100+100*i,n,"rfc10-unit:"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_bin=8,min_worlds=2)

    def setUp(self):
        self.c,self.h,self.cue,_=make_world(19,71000,"rfc10-unit",self.m,self.u,self.f,self.b)
        self.L=PersistentContextLearner(self.b,self.seed);self.l=EvidenceLedger(self.c)
        self.t=self.L.begin(self.c,self.l,self.cue);self.memory=OutcomeMemory(history=4)
        self.snap=self.memory.begin(self.t,self.l)
        self.start=self.c.ids[0];self.rng=np.random.default_rng(42)

    def test_retention_uses_probation_slot(self):
        L=self.L
        for ident,updates,used in (("old_verified",9,1),("recent_trial",0,10),("recent_verified",4,9)):
            L.contexts[ident]=ContextEngram({}, {}, updates);L.last_used[ident]=used
        self.assertEqual(L.protected,{"old_verified","recent_verified"})
        self.assertEqual(L._eviction_candidate({"old_verified","recent_trial","recent_verified"}),"recent_trial")
        self.assertEqual(L.protected_saves,1);self.assertEqual(L.verified_evictions,0)
        self.assertEqual(L.active,self.t.snapshot.expert_id) # retention does not activate a memory

    def test_persistent_slot_limit(self):
        L=self.L;L.max_experts=2
        L.contexts["old"]=ContextEngram({}, {},99);L.last_used["old"]=0
        self.assertFalse(L.protected)
        self.assertEqual(L._eviction_candidate({"old"}),"old")

    def test_calibration_support_scope_and_return_bound(self):
        k=next(iter(self.c.proposals));p,supported=_prob(self.t,k);b=_bin(self.t,k,p,supported)
        weak=replace(self.snap,residuals=MappingProxyType({b:(3,.8)}))
        self.assertEqual(weak.failure(self.t,k),(1-p,False))
        strong=replace(weak,residuals=MappingProxyType({b:(8,.8)}),return_worlds=8,nonreturn_rate=.8)
        q,used=strong.failure(self.t,k);self.assertTrue(used);self.assertGreaterEqual(q,1-p)
        self.assertLessEqual(q,1.);self.assertLess(strong.return_cap(),.95)
        self.assertAlmostEqual(replace(strong,return_worlds=3).return_cap(),.95)
        with self.assertRaises(ValueError):strong.failure(replace(self.t,scope="foreign"),k)
        self.assertEqual(self.snap.failure(self.t,k),(1-p,False))

    def test_outcome_requires_real_feedback_and_one_use(self):
        planner=TicketRiskPlanner(self.c,self.t)
        z=next(self.c.proposals[self.start,r].target for r in self.c.costs if self.c.proposals[self.start,r].target not in (None,self.start))
        s=ExperienceSession(planner,self.l,measured(self.c,self.start,self.rng,"rfc10-start"),z,self.t,
             rng=self.rng,max_extra_attempts=0,max_attempts=4,max_energy=4.,allow_probe=True)
        d=s.decide();self.assertIsNotNone(d.request)
        self.assertEqual(len(self.l.receipts),0)
        with self.assertRaises(ValueError):self.memory.finish(s)
        a=d.request;dst=self.h[a.source,a.relation]
        s.accept(Feedback(a.request_id,a.relation,a.source,"blocked" if dst is None else "traversed",
                         measured(self.c,a.source if dst is None else dst,self.rng,"rfc10-end")))
        res=self.memory.finish(s)
        self.assertEqual(res["risk_rows"],1);self.assertEqual(res["risk_calibrated"],0)
        self.assertAlmostEqual(res["risk_raw"],res["risk_corrected"])
        with self.assertRaises(ValueError):self.memory.finish(s)
        with self.assertRaises(ValueError):self.memory.begin(self.t,EvidenceLedger(self.c))

    def test_external_traversal_not_credited_as_session_feedback(self):
        p=TicketRiskPlanner(self.c,self.t)
        s=ExperienceSession(p,self.l,measured(self.c,self.start,self.rng,"rfc10-external-start"),self.start,self.t,
             rng=self.rng,max_extra_attempts=0,max_attempts=4,max_energy=4.,allow_probe=True)
        s.decide()
        r=next(iter(self.c.costs));self.l.record(EdgeReceipt(self.c.scope,"rfc10-unissued","unit",self.start,r,self.start,"blocked"))
        with self.assertRaises(ValueError):self.memory.finish(s)
        self.assertEqual(len(self.memory.worlds),0)

    def test_prior_world_groups_and_history_bound(self):
        memory=OutcomeMemory(history=2,max_worlds=3)
        for j in range(3):
            c,h,cue,_=make_world(19,72000+j,"rfc10-memory",self.m,self.u,self.f,self.b)
            l=EvidenceLedger(c);L=PersistentContextLearner(self.b,self.seed);t=L.begin(c,l,cue)
            snap=memory.begin(t,l)
            self.assertLessEqual(max(snap.coverage.values(),default=0),min(j,2))
            p=TicketRiskPlanner(c,t);a=c.ids[0]
            z=next(c.proposals[a,r].target for r in c.costs if c.proposals[a,r].target not in (None,a))
            s=ExperienceSession(p,l,measured(c,a,self.rng,f"rfc10-mem-start:{j}"),z,t,rng=self.rng,
                               max_extra_attempts=0,max_attempts=4,max_energy=4.,allow_probe=True)
            d=s.decide();self.assertIsNotNone(d.request);q=d.request;dst=h[q.source,q.relation]
            self.assertEqual(len(l.receipts),0)
            s.accept(Feedback(q.request_id,q.relation,q.source,"blocked" if dst is None else "traversed",
                         measured(c,q.source if dst is None else dst,self.rng,f"rfc10-mem-end:{j}")))
            self.assertEqual(memory.finish(s)["risk_rows"],1)
        self.assertEqual(len(memory.batches),2);self.assertEqual(len(memory.worlds),3)

    def _plans(self):
        a,b=list(self.c.costs)[:2];d=self.c.ids[-1]
        # Controlled candidate paths solely to test arbitration. Real search
        # integration and feedback are independently covered by paired audit.
        def path(r):
            return PathHypothesis((PlanEdge(self.start,r,d,"geometric_candidate"),),2.,1.,1,
               IntegratedPath(1,0.,0.,1,"consistent"),"geometric_candidate",self.c.scope,self.l.version)
        return path(a),path(b)

    def test_choice_preserves_compute_and_evidence(self):
        a,b=self._plans()
        result=SearchResult("hypotheses",(a,b),4,5,6,False,7,False,2)
        planner=MissionForagingPlanner(self.c,self.t,self.snap)
        with patch.object(TicketRiskPlanner,"search",return_value=result) as search, \
             patch.object(planner,"_value",side_effect=[2.,0.]),patch.object(planner,"_path_risk",return_value=.1):
            q=planner.search(self.l,self.start,self.c.ids[-1],alternatives=1)
        self.assertEqual(search.call_args.kwargs["alternatives"],2)
        self.assertEqual(q,replace(result,hypotheses=(b,a)))
        self.assertEqual(planner.switches,1);self.assertEqual(self.l.version,0)

    def test_reject_unintegrated_and_risky_candidate(self):
        a,b=self._plans();planner=MissionForagingPlanner(self.c,self.t,self.snap)
        invalid=replace(b,integration=replace(b.integration,prefix=0))
        result=SearchResult("hypotheses",(a,invalid),4,5,6,False,7,False,2)
        with patch.object(TicketRiskPlanner,"search",return_value=result):
            self.assertIs(planner.search(self.l,self.start,self.c.ids[-1],alternatives=1),result)
        result=replace(result,hypotheses=(a,b))
        with patch.object(TicketRiskPlanner,"search",return_value=result),patch.object(planner,"_path_risk",side_effect=[.8,.1]):
            self.assertIs(planner.search(self.l,self.start,self.c.ids[-1],alternatives=1),result)
        self.assertEqual(planner.switches,0);self.assertEqual(planner.risk_rejections,1)

    def test_no_switch_after_predictive_suspension_or_over_budget(self):
        a,b=self._plans();p=MissionForagingPlanner(self.c,self.t,self.snap,extra_energy=0.)
        more=replace(b,energy=2.)
        result=SearchResult("hypotheses",(a,more),4,5,6,False,7,False,2)
        with patch.object(TicketRiskPlanner,"search",return_value=result):
            self.assertIs(p.search(self.l,self.start,self.c.ids[-1],alternatives=1),result)
        result=replace(result,hypotheses=(a,b))
        with patch.object(TicketRiskPlanner,"search",return_value=result),patch.object(p.monitor,"update",return_value=True):
            self.assertIs(p.search(self.l,self.start,self.c.ids[-1],alternatives=1),result)
        self.assertEqual(p.switches,0)

    def test_route_control_does_not_change_ranking(self):
        a,b=self._plans();p=MissionForagingPlanner(self.c,self.t,self.snap,forage=False)
        result=SearchResult("hypotheses",(a,b),4,5,6,False,7,False,2)
        with patch.object(TicketRiskPlanner,"search",return_value=result):
            self.assertIs(p.search(self.l,self.start,self.c.ids[-1],alternatives=1),result)
        self.assertEqual(p.opportunities,1);self.assertEqual(p.switches,0)


if __name__=="__main__":unittest.main()
