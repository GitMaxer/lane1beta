"""RFC-09 unit regressions: conditional reserves, actual recovery, balanced evidence."""
from dataclasses import replace
from types import MappingProxyType
import unittest
import numpy as np
from affordance_audit import dataset, make_world
from plasticity_audit import shifted_world, observed_trial
from planning_audit import learn, measured
from predictive_affordance import AffordanceBank, Estimate, _features
from epistemic_geometry import EpistemicLearner, ExperienceRow
from experience_acquisition import TicketRiskPlanner
from return_navigation import (ReturnConstrainedSession,build_return_atlas,choose_tour,
                               action_macs,local_context)
from context_memory import (BalancedContextLearner,CellScore,balanced_summary,
                            ContextEngram,balanced_fit_rows)
from recurrent_planning import EvidenceLedger, EdgeReceipt, Feedback, SearchBudget, GeometricPlanner
from emergent_roles import _frozen


class ReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(17)
        parts=[dataset(17,100+100*i,n,"rfc09-unit-return:"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_bin=8,min_worlds=2)

    def setUp(self):
        self.c,self.h,self.cue,_=make_world(17,67000,"rfc09-return",self.m,self.u,self.f,self.b)
        self.l=EvidenceLedger(self.c);self.L=EpistemicLearner(self.b,self.seed)
        t=self.L.begin(self.c,self.l,self.cue)
        # Controlled unit-only forecasts (not fitted/evaluation data). Keep
        # actual evidence ledger empty, test precise scenario choices.
        ident=t.snapshot.expert_id
        tab={k:MappingProxyType({"available":Estimate(.95,.5,"unit"),"nominal":Estimate(.92,.5,"unit"),
                                 "return3":Estimate(None,.5,"unit")}) for k in self.c.proposals}
        self.t=replace(t,predictions=MappingProxyType({ident:MappingProxyType(tab)}))
        self.a=self.c.ids[0];self.r=next(iter(self.c.costs));self.z=self.c.proposals[self.a,self.r].target
        assert self.z is not None and self.z!=self.a
        self.j=0;self.rng=np.random.default_rng(42)
        self.budget=SearchBudget(max_steps=8,max_energy=8.,max_expansions=512,max_generated=2048,max_potential_scans=4096)
    def receipt(self,a,r,d=None):
        self.j+=1;self.l.record(EdgeReceipt(self.c.scope,f"unit:receipt:{self.j}","unit",a,r,a if d is None else d,
                                           "blocked" if d is None else "traversed"))
    def session(self,*,extra=8,predictive=True,allow=True,goal=None):
        return ReturnConstrainedSession(GeometricPlanner(self.c),self.l,measured(self.c,self.a,self.rng,"unit:start"),
                          self.a if goal is None else goal,self.t,mode="epistemic",rng=self.rng,max_extra_attempts=extra,
                          allow_probe=allow,max_attempts=12,max_energy=12.,budget=self.budget,predictive=predictive)
    def feedback(self,s,request,d=None):
        self.j+=1;return s.accept(Feedback(request.request_id,request.relation,request.source,
           "blocked" if d is None else "traversed",measured(self.c,request.source if d is None else d,self.rng,f"unit:feedback:{self.j}")))
    def query(self,atlas,node,**kw):
        args=dict(steps=8,energy=8.,risk=.95,unknown=8,macs=100000);args.update(kw)
        return atlas.query(self.l,node,**args)
    def prepare_witnessed(self):
        other=next(r for r in self.c.costs if r!=self.r)
        self.receipt(self.z,self.r,self.a);self.receipt(self.a,other)
    def test_reverse_atlas_only_real_directed_edges(self):
        self.receipt(self.z,self.r,self.a)
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget,predictive=False)
        q=self.query(p,self.z)
        self.assertEqual(q.energy,1.);self.assertEqual(q.unknown,0)
        self.assertEqual(q.edges[0].source,self.z);self.assertTrue(q.edges[0].event_ids)
        away=self.c.ids[-1];self.assertIsNone(self.query(p,away))
    def test_confirmed_atlas_matches_independent_shortest_path(self):
        from hierarchical_geometry import confirmed_dijkstra
        # Independent actual recorded edges, including directed redirects.
        for j,k in enumerate(self.c.proposals):
            if j%3!=0:
                dst=self.h[k];self.receipt(*k,dst)
        budget=replace(self.budget,max_steps=24,max_energy=24.,max_expansions=4096,max_generated=16384)
        p=build_return_atlas(self.c,self.l,self.t,self.a,budget,predictive=False)
        for node in self.c.ids:
            expected=confirmed_dijkstra(self.l,node,self.a)
            actual=self.query(p,node,steps=24,energy=24.)
            if expected.status=="evidence_path":
                self.assertIsNotNone(actual);self.assertAlmostEqual(actual.energy,expected.energy)
                self.assertEqual(actual.unknown,0)
            else:self.assertIsNone(actual)
    def test_no_inferred_inverse(self):
        self.receipt(self.a,self.r,self.z)
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget,predictive=False)
        self.assertIsNone(self.query(p,self.z))
    def test_foreign_or_stale_atlas(self):
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget)
        with self.assertRaises(ValueError):p.query(EvidenceLedger(self.c),self.a,steps=8,energy=8,risk=1,unknown=8,macs=100000)
        self.receipt(self.z,self.r,self.a)
        with self.assertRaises(ValueError):self.query(p,self.a)
    def test_conflict_removes_known_arc(self):
        self.receipt(self.z,self.r,self.a);self.receipt(self.z,self.r)
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget)
        self.assertIsNone(self.query(p,self.z))
    def test_reverse_paths_respect_all_budgets(self):
        self.receipt(self.z,self.r,self.a)
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget)
        for kw in (dict(steps=0),dict(energy=.5),dict(macs=action_macs(self.c,self.r)-1)):
            self.assertIsNone(self.query(p,self.z,**kw))
        self.assertIsNotNone(self.query(p,self.z,unknown=0,risk=0))
    def test_predicted_paths_not_receipts(self):
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget,predictive=True)
        q=self.query(p,self.z)
        self.assertIsNotNone(q);self.assertGreater(q.unknown,0)
        self.assertTrue(all(e.evidence=="geometric_candidate" and not e.event_ids for e in q.edges))
        self.assertEqual(self.l.version,0)
    def test_prediction_abstention_excludes_hypothetical_return(self):
        t=replace(self.t,snapshot=replace(self.t.snapshot,expert_id=None))
        p=build_return_atlas(self.c,self.l,t,self.a,self.budget,predictive=True)
        self.assertIsNone(self.query(p,self.z))
    def test_partial_atlas_work_bounds(self):
        b=replace(self.budget,max_potential_scans=2,max_generated=2,max_expansions=1)
        p=build_return_atlas(self.c,self.l,self.t,self.a,b,predictive=True)
        self.assertLessEqual(p.scans,2);self.assertLessEqual(p.generated,2);self.assertLessEqual(p.expansions,1)
        self.assertTrue(p.bounded)
    def test_witnessed_tour_reserves_blocked_and_nominal(self):
        self.prepare_witnessed()
        found=choose_tour(self.c,self.l,self.t,self.a,self.budget,predictive=False)
        q=found.tour;self.assertIsNotNone(q);self.assertEqual(q.source,self.a);self.assertEqual(q.target,self.z)
        self.assertEqual(q.blocked_return.edges,());self.assertEqual(q.nominal_return.unknown,0)
        self.assertEqual(q.reserve_energy,2.);self.assertEqual(q.reserve_steps,2)
    def test_no_probe_when_return_reserve_insufficient(self):
        self.prepare_witnessed()
        for b in (replace(self.budget,max_steps=1),replace(self.budget,max_energy=1.),
                  replace(self.budget,max_integration_macs=action_macs(self.c,self.r))):
            self.assertIsNone(choose_tour(self.c,self.l,self.t,self.a,b,predictive=False).tour)
        self.assertIsNone(choose_tour(self.c,self.l,self.t,self.a,self.budget,predictive=False,receipt_budget=1).tour)
    def test_witnessed_rejects_unconfirmed_destination(self):
        self.assertIsNone(choose_tour(self.c,self.l,self.t,self.a,self.budget,predictive=False).tour)
    def test_blocked_branch_cannot_use_probed_edge(self):
        # If a hypothetical source-return path uses the tested action,
        # exclusion removes it from the candidate set.
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget,predictive=True)
        q=self.query(p,self.z);self.assertIsNotNone(q)
        k=(q.edges[0].source,q.edges[0].relation)
        other=self.query(p,self.z,exclude=k)
        self.assertTrue(other is None or all((e.source,e.relation)!=k for e in other.edges))
    def test_witnessed_round_trip_actual_and_budget(self):
        self.prepare_witnessed();s=self.session(extra=2,predictive=False);self.assertEqual(s.decide().status,"goal_observed")
        v=self.l.version;d=s.explore();self.assertEqual(d.status,"outward_probe_requested");self.assertEqual(self.l.version,v)
        self.assertEqual(s.explore().status,"awaiting_observation")
        self.feedback(s,d.request,self.z);self.assertEqual(s.node,self.z)
        q=s.explore();self.assertEqual(q.status,"return_requested");self.assertEqual(q.request.kind,"observed_step")
        self.feedback(s,q.request,self.a);self.assertEqual(s.node,self.a);self.assertEqual(s.tours_returned,1)
        self.assertEqual(s.energy,2.);self.assertIsNone(s.explore().request)
    def test_blocked_probe_spends_energy_returns_at_anchor(self):
        self.prepare_witnessed();s=self.session(extra=2,predictive=False);s.decide();d=s.explore()
        self.feedback(s,d.request)
        self.assertEqual(s.energy,1.);self.assertEqual(s.tours_returned,1);self.assertEqual(s.node,self.a)
        q=s.explore();self.assertIsNone(q.request)
    def test_redirect_recovery_uses_actual_state(self):
        self.prepare_witnessed();s=self.session(extra=5,predictive=False);s.decide();d=s.explore()
        away=next(x for x in self.c.ids if x not in (self.a,self.z))
        self.feedback(s,d.request,away)
        self.assertEqual(s.redirects,1);self.assertEqual(s.node,away);self.assertEqual(s.tours_returned,0)
        q=s.explore()
        if q.request:self.assertEqual(q.request.source,away);self.assertNotEqual(q.status,"outward_probe_requested")
        self.assertEqual(s.tours,1)
    def test_no_exploration_before_goal_or_when_disabled(self):
        s=self.session(goal=self.z)
        with self.assertRaises(ValueError):s.explore()
        # Separate ledger for disabled session.
        self.l=EvidenceLedger(self.c);s=self.session(allow=False);s.decide();self.assertEqual(s.explore().status,"acquisition_disabled")
    def test_conflicting_return_stops(self):
        self.prepare_witnessed();s=self.session(extra=4,predictive=False);s.decide()
        d=s.explore();self.feedback(s,d.request,self.z);q=s.explore()
        self.feedback(s,q.request) # observed edge contradicted
        self.assertTrue(s.conflict);self.assertEqual(s.explore().status,"evidence_conflict")
    def test_predictive_tour_budget_counts_unknown_return(self):
        t=choose_tour(self.c,self.l,self.t,self.a,self.budget,predictive=True).tour
        self.assertIsNotNone(t);self.assertGreater(t.nominal_return.unknown,0)
        b=replace(self.budget,max_unknown=1)
        self.assertIsNone(choose_tour(self.c,self.l,self.t,self.a,b,predictive=True).tour)
    def test_no_fake_return_after_exhaustion(self):
        self.prepare_witnessed();s=self.session(extra=2,predictive=False);s.decide();d=s.explore()
        away=next(x for x in self.c.ids if x not in (self.a,self.z))
        self.feedback(s,d.request,away);q=s.explore()
        if q.request:self.feedback(s,q.request)
        self.assertNotEqual(s.node,self.a);self.assertEqual(s.tours_returned,0)

    def test_local_gate_only_after_fresh_diverse_receipts(self):
        q=local_context(self.t,self.l)
        self.assertEqual(q.expert_id,self.t.snapshot.expert_id);self.assertEqual(q.status,"insufficient_local_evidence")
        self.assertEqual(self.l.version,0)
    def test_local_gate_selects_temporary_hypothesis_without_mutation(self):
        groups={}
        for k,v in self.t.values.items():groups.setdefault((k[1],v.cell),[]).append(k)
        keys=[k for v in groups.values() for k in v[:2]]
        outcomes={}
        for j,k in enumerate(keys):
            y=int(j%2==0);outcomes[k]=y
            self.receipt(*k,self.c.proposals[k].target if y else None)
        old=self.t.snapshot.expert_id
        alt={k:MappingProxyType({"nominal":Estimate(.9 if outcomes.get(k,0) else .1,.5,"unit"),
                                "available":Estimate(.9 if outcomes.get(k,0) else .1,.5,"unit")})
             for k in self.c.proposals}
        t=replace(self.t,predictions=MappingProxyType({**self.t.predictions,"alternate":MappingProxyType(alt)}))
        q=local_context(t,self.l);self.assertEqual(q.status,"local_hypothesis");self.assertEqual(q.expert_id,"alternate")
        self.assertEqual(t.snapshot.expert_id,old);self.assertEqual(self.L.active,old)
        self.assertEqual(self.l.version,len(keys))
    def test_local_gate_rejects_foreign_scope(self):
        with self.assertRaises(ValueError):local_context(replace(self.t,scope="foreign"),self.l)
    def test_local_abstention_changes_no_global_ticket(self):
        p=build_return_atlas(self.c,self.l,self.t,self.a,self.budget,predictive=True,expert_id=None)
        self.assertIsNone(self.query(p,self.z))
        self.assertIsNotNone(self.t.snapshot.expert_id)
    def test_local_gate_no_pre_goal_state_changes(self):
        s=self.session();s.decide();self.assertIsNone(s.local_context_result)


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(41)
        cls.parts=[dataset(41,100+100*i,n,"rfc09-unit-context:"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*cls.parts,min_bin=8,min_worlds=2)
    def setUp(self):
        self.L=BalancedContextLearner(self.b,self.seed,parts=(8,4,4),fit_every=4,tournament=8,min_edges=12,min_worlds=3)
    def world(self,i,phase="original"):
        c,h,cue,_=shifted_world(41,69000+i,self.m,self.u,self.f,self.b,phase)
        return c,h,cue,EvidenceLedger(c)
    def step(self,i,phase="original",empty=False):
        c,h,cue,l=self.world(i,phase);t=self.L.begin(c,l,cue)
        if not empty:observed_trial(c,h,l,c.world+":unit")
        return t,self.L.finish(l),l
    def test_balanced_dominant_cell_not_decisive(self):
        # 100 favorable rows vs 3 small adverse cells; cell balancing sees
        # adverse evidence rather than allowing repeated one-cell rows to win.
        batch=(CellScore(("A",0),100,100,.05,.35,50),CellScore(("A",1),4,4,.4,.2,2),
               CellScore(("B",0),4,4,.4,.2,2),CellScore(("B",1),4,4,.4,.2,2))
        q=balanced_summary([batch]*4)
        self.assertGreater(q.excess,0);self.assertEqual(q.cells,4);self.assertEqual(q.good,1)
    def test_minimum_diverse_support(self):
        batch=(CellScore(("A",0),100,100,0.,.5,50),)
        self.assertIsNone(balanced_summary([batch]*10))
        self.assertIsNone(balanced_summary([batch,()]))
    def test_world_equal_weight_within_cell(self):
        a=(CellScore(("A",0),100,100,0.,.4,50),CellScore(("B",1),4,4,.1,.4,2),CellScore(("B",2),4,4,.1,.4,2))
        b=(CellScore(("A",0),4,4,.4,0.,2),CellScore(("B",1),4,4,.1,.4,2),CellScore(("B",2),4,4,.1,.4,2))
        q=balanced_summary([a,b,a,b]);self.assertAlmostEqual(q.excess,-.2)
    def test_fingerprint_requires_overlap_and_support(self):
        e=ContextEngram({},{});batch=[CellScore(("A",i),4,4,.1,.3,2) for i in range(3)]
        sig={("A",i):.5 for i in range(3)}
        e.accumulate(batch);self.assertIsNone(e.distance(sig))
        e.accumulate(batch);self.assertEqual(e.distance(sig),0.)
        self.assertIsNone(e.distance({("B",0):.5}))
    def test_fit_balance_retains_existing_rows_only(self):
        rows=[ExperienceRow(s,_frozen(_features(self.b,s.relation,s.source,s.cue))) for s in self.parts[0]]
        chosen=balanced_fit_rows(rows,max_rows=24)
        self.assertEqual(len(chosen),24);self.assertEqual(len({id(r) for r in chosen}),24)
        self.assertTrue(all(any(r is t for t in rows) for r in chosen))
    def test_replay_and_operator_event_guard(self):
        _,_,old=self.step(1)
        c,h,cue,l=self.world(2);self.L.begin(c,l,cue);l.start(next(iter(old.used_events)))
        with self.assertRaises(ValueError):self.L.finish(l)
    def test_conflicts_and_inspections_not_labels(self):
        c,h,cue,l=self.world(3);self.L.begin(c,l,cue);a=c.ids[0]
        l.record(EdgeReceipt(c.scope,"unit:inspect","unit",a,"A",a,"blocked",kind="independent_inspection"))
        l.record(EdgeReceipt(c.scope,"unit:conflict1","unit",a,"B",c.ids[1],"traversed"))
        l.record(EdgeReceipt(c.scope,"unit:conflict2","unit",a,"B",a,"blocked"))
        q=self.L.finish(l);self.assertEqual(q.rows,0);self.assertTrue(all(x.n==0 for x in q.scores.values()))
    def test_ticket_and_candidate_future_gate(self):
        for i in range(40):
            t,q,l=self.step(100+i,"reversed")
            if q.candidate:
                self.assertNotIn(q.candidate,t.predictions);self.assertFalse(self.L.balanced[q.candidate])
                self.assertEqual(self.L.streak[q.candidate],0);self.assertNotEqual(self.L.active,q.candidate)
                break
        else:self.fail("candidate did not fit in controlled dense unit stream")
    def test_context_retains_seed_and_detects_drift(self):
        for i in range(8):self.step(200+i)
        self.assertEqual(self.L.active,self.L.seed);self.assertGreater(self.L.contexts[self.L.seed].updates,0)
        for i in range(8):self.step(220+i,"reversed")
        self.assertIsNone(self.L.active);self.assertGreater(self.L.regime,0)
        for i in range(12):self.step(240+i)
        self.assertEqual(self.L.active,self.L.seed);self.assertGreater(self.L.context_recalls,0)
    def test_empty_world_ages_and_does_not_confirm(self):
        for i in range(8):self.step(300+i,empty=True)
        self.assertIsNone(self.L.active)
        self.assertEqual(self.L.streak[self.L.seed],0);self.assertEqual(self.L.contexts[self.L.seed].updates,0)


if __name__=="__main__":unittest.main()
