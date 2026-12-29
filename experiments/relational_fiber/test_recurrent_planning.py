"""RFC-05: search, immutable catalog, receipts, budgets, feedback and negative cases."""
from dataclasses import replace
import unittest
import numpy as np

from recurrent_planning import (GeometricCatalog,GeometricPlanner,EvidenceLedger,EdgeReceipt,
    SearchBudget,StateObservation,Feedback,RecurrentSession,ActiveInspection,
    consolidate_traversal,integrate_path,PlanEdge)
from planning_audit import learn, graph, distances
from transport_audit import orbit,group
from noncommutative_geometry import MetricFrame
from connectome import RelationalFiberConnectome


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m,u,cls.frame,cls.bank=learn(17)
        cls.index,cls.points=orbit(1717,u,group(),"p5unit:world")
        cls.clean,_,_=graph(cls.points,cls.index.ids,m,np.random.default_rng(42),"clean")
        cls.catalog=GeometricCatalog.build(cls.index,cls.bank,cls.frame,world="unit",epoch="0")
        cls.node=cls.index.ids[0]
        cls.goal=max(distances(cls.clean,cls.node),key=distances(cls.clean,cls.node).get)

    def setUp(self):
        self.c=self.catalog;self.l=EvidenceLedger(self.c);self.p=GeometricPlanner(self.c)
        self.n=self.node;self.seq=0

    def obs(self,node=None,event=None,radius=0.,state=None,scope=None):
        self.seq+=1
        node=node or self.n
        return StateObservation(scope or self.c.scope,event or f"unit:obs:{self.seq}","sensor",node,
                                self.c.frame.local(self.c.anchor(node)) if state is None else state,radius)

    def receipt(self,src,r,dest=None,event=None,outcome="traversed",request=None,kind="traversal"):
        self.seq+=1
        return EdgeReceipt(self.c.scope,event or f"unit:edge:{self.seq}","sensor",src,r,
                           dest or src,outcome,request,kind)

    def known(self,src,r,dest=None):
        return self.l.record(self.receipt(src,r,dest or self.clean[src,r]))

    def session(self,goal=None,**kwargs):
        return RecurrentSession(self.p,self.l,self.obs(),goal or self.goal,**kwargs)

    def deliver(self,s,q,dest=None,outcome="traversed",obs=None):
        return s.accept(Feedback(q.request_id,q.relation,q.source,outcome,
                                 obs or self.obs(dest or self.clean[q.source,q.relation])))

    def test_catalog_immutable_and_exact_single_step(self):
        self.assertEqual(self.c.anchor_digest,self.index.anchor_digest())
        self.assertTrue(all(p.target==self.clean[k] for k,p in self.c.proposals.items()))
        with self.assertRaises(ValueError):self.c.anchors.flags.writeable=True
        with self.assertRaises(TypeError):self.c.proposals[self.n,"A"]=None
        self.assertEqual(self.c.pair_scans,len(self.c.ids)**2*2)

    def test_catalog_budget_and_lineage(self):
        for kw in (dict(max_nodes=1),dict(max_pairs=1),dict(max_macs=1),dict(costs={"missing":1}),
                   dict(costs={"A":0})):
            with self.assertRaises(ValueError):
                GeometricCatalog.build(self.index,self.bank,self.frame,world="u",epoch="0",**kw)
        bad=MetricFrame.identity(self.bank.dim,"other-space")
        with self.assertRaises(ValueError):
            GeometricCatalog.build(self.index,self.bank,bad,world="u",epoch="0")

    def test_collisions_are_not_guessed(self):
        a=self.index.anchor(self.n)
        idx=RelationalFiberConnectome({"dup1":a,"dup2":a},("r",))
        c=GeometricCatalog.build(idx,self.bank,self.frame,world="dup",epoch="1")
        self.assertTrue(all(x.target is None for x in c.proposals.values()))

    def test_scope_and_training_replay(self):
        sha=next(iter(self.bank.seen_events))
        with self.assertRaises(ValueError):self.l.record(self.receipt(self.n,"A",self.clean[self.n,"A"],event=sha))
        with self.assertRaises(ValueError):self.l.record(replace(self.receipt(self.n,"A"),scope="wrong"))
        self.assertEqual(self.l.version,0)

    def test_receipt_replay_and_request_replay(self):
        r=self.receipt(self.n,"A",self.clean[self.n,"A"],request="req")
        self.l.record(r)
        for x in (r,replace(r,event_id="different")):
            with self.assertRaises(ValueError):self.l.record(x)
        self.assertEqual(self.l.version,1)

    def test_conflict_sticky_and_blocked_edges_skipped(self):
        self.known(self.n,"A")
        blocked=self.receipt(self.n,"A",outcome="blocked")
        self.assertEqual(self.l.record(blocked).status,"conflict")
        self.assertEqual(self.known(self.n,"A").status,"conflict")
        self.l.record(self.receipt(self.n,"B",outcome="blocked"))
        result=self.p.search(self.l,self.n,self.goal)
        self.assertFalse(result.hypotheses)
        self.assertEqual(result.status,"no_candidate")

    def test_epoch_rebind_invalidates_edges_not_event_ids(self):
        r=self.receipt(self.n,"A",self.clean[self.n,"A"])
        self.l.record(r)
        c=GeometricCatalog.build(self.index,self.bank,self.frame,world="unit",epoch="1")
        l=self.l.rebind(c)
        self.assertIsNone(l.edge(self.n,"A"))
        with self.assertRaises(ValueError):l.record(replace(r,scope=c.scope))
        with self.assertRaises(ValueError):self.p.search(l,self.n,self.goal)

    def test_search_distinct_first_actions_and_independent_optimum(self):
        out=self.p.search(self.l,self.n,self.goal,alternatives=2)
        self.assertEqual(len(out.hypotheses),2)
        self.assertNotEqual(out.hypotheses[0].relations[0],out.hypotheses[1].relations[0])
        self.assertEqual(len(out.hypotheses[0].edges),distances(self.clean,self.n)[self.goal])
        self.assertEqual(out.hypotheses[0].status,"geometric_candidate")
        self.assertEqual(self.l.version,0)

    def test_potential_matches_dijkstra_and_cache(self):
        a=self.p.search(self.l,self.n,self.goal,alternatives=1)
        b=self.p.search(self.l,self.n,self.goal,alternatives=1,use_potential=False)
        again=self.p.search(self.l,self.n,self.goal,alternatives=1)
        self.assertAlmostEqual(a.hypotheses[0].cost,b.hypotheses[0].cost)
        self.assertLessEqual(a.expansions,b.expansions)
        self.assertTrue(again.potential_cache_hit)
        self.assertEqual(again.potential_scans,0)

    def test_redirect_invalidates_potential_and_uses_observed_edge(self):
        self.p.search(self.l,self.n,self.goal,alternatives=1)
        target=next(x for x in self.c.ids if x not in (self.n,self.clean[self.n,"A"]))
        self.known(self.n,"A",target)
        a=self.p.search(self.l,self.n,target,alternatives=1,allow_unknown=False)
        self.assertEqual(a.hypotheses[0].relations,("A",))
        self.assertEqual(a.hypotheses[0].status,"evidence_path")
        self.assertEqual(a.hypotheses[0].integration.status,"inconsistent")
        b=self.p.search(self.l,self.n,self.goal,alternatives=1)
        self.assertFalse(b.potential_cache_hit)

    def test_search_energy_unknown_and_work_budgets(self):
        for b in (SearchBudget(max_steps=0),SearchBudget(max_expansions=0),
                  SearchBudget(max_generated=0),SearchBudget(max_energy=0.),
                  SearchBudget(max_unknown=0)):
            self.assertFalse(self.p.search(self.l,self.n,self.goal,budget=b).hypotheses)
        b=SearchBudget(max_generated=3,max_expansions=1,max_potential_scans=1,max_integration_macs=0)
        out=self.p.search(self.l,self.n,self.goal,budget=b)
        self.assertLessEqual(out.generated,3);self.assertLessEqual(out.expansions,1)
        self.assertEqual(out.potential_scans,0)

    def test_integration_never_snaps_and_marks_uncertainty(self):
        out=self.p.search(self.l,self.n,self.goal,alternatives=1)
        e=out.hypotheses[0].edges
        integ=integrate_path(self.c,self.c.anchor(self.n),.2,e,1_000_000)
        self.assertLess(integ.prefix,len(e))
        self.assertGreater(integ.radius,.2)
        self.assertEqual(integrate_path(self.c,self.c.anchor(self.n),0.,e,0).status,"budget")

    def test_weighted_energy_preference(self):
        c=GeometricCatalog.build(self.index,self.bank,self.frame,world="weighted",epoch="0",costs={"A":1,"B":4})
        p=GeometricPlanner(c);l=EvidenceLedger(c)
        a=p.search(l,self.n,self.goal,alternatives=1)
        b=p.search(l,self.n,self.goal,alternatives=1,use_potential=False)
        self.assertAlmostEqual(a.hypotheses[0].cost,b.hypotheses[0].cost)
        self.assertAlmostEqual(a.hypotheses[0].energy,sum(c.costs[e.relation] for e in a.hypotheses[0].edges))

    def test_confirmed_only_no_probe(self):
        s=self.session()
        decision=s.decide()
        self.assertIsNone(decision.request)
        self.assertEqual(self.l.version,0)
        self.assertEqual(s.node,self.n)

    def test_pending_requires_actual_receipt_not_prediction(self):
        goal=self.clean[self.n,"A"]
        s=self.session(goal,allow_probe=True)
        d=s.decide();q=d.request
        self.assertEqual(q.kind,"probe");self.assertEqual(s.node,self.n);self.assertEqual(self.l.version,0)
        self.assertEqual(s.decide().status,"awaiting_observation")
        with self.assertRaises(ValueError):s.accept(Feedback("wrong",q.relation,q.source,"traversed",self.obs(goal)))
        self.assertEqual(s.pending,q);self.assertEqual(self.l.version,0)
        self.deliver(s,q)
        self.assertEqual(s.decide().status,"goal_observed")

    def test_blocked_replan_and_no_repeat(self):
        s=self.session(allow_probe=True)
        q=s.decide().request
        self.deliver(s,q,self.n,outcome="blocked")
        self.assertEqual(self.l.edge(self.n,q.relation).status,"blocked")
        new=s.decide().request
        self.assertIsNotNone(new);self.assertNotEqual(new.relation,q.relation)

    def test_unexpected_destination_replans_from_measurement(self):
        s=self.session(allow_probe=True)
        q=s.decide().request
        tgt=next(i for i in self.c.ids if i not in (q.expected,self.n,self.goal))
        o=self.obs(tgt)
        r=self.deliver(s,q,tgt,obs=o)
        self.assertEqual(s.node,tgt)
        self.assertGreater(r.prediction_error,r.prediction_radius)
        self.assertEqual(self.l.edge(q.source,q.relation).destination,tgt)
        self.assertIsNotNone(s.decide().request)

    def test_bad_feedback_is_transactional(self):
        s=self.session(allow_probe=True)
        q=s.decide().request
        tgt=self.clean[q.source,q.relation]
        for o in (self.obs(tgt,scope="bad"),self.obs(tgt,state=-self.c.anchor(tgt)),
                  self.obs(tgt,radius=100.),self.obs(tgt,event=s.initial_event)):
            with self.assertRaises(ValueError):self.deliver(s,q,obs=o)
            self.assertEqual(s.pending,q);self.assertEqual(self.l.version,0)
        self.deliver(s,q,tgt)
        with self.assertRaises(ValueError):self.deliver(s,q,tgt)
        self.assertEqual(self.l.version,1)

    def test_measurement_copy_and_goal_observed(self):
        x=self.c.anchor(self.n).copy()
        s=RecurrentSession(self.p,self.l,self.obs(state=x),self.n)
        x[:]=0
        self.assertAlmostEqual(np.linalg.norm(s.state),1.,places=6)
        self.assertEqual(s.decide().status,"goal_observed")
        self.assertEqual(len(s.history),0)

    def test_session_global_budget(self):
        s=self.session(allow_probe=True,max_total_generated=1,max_total_expansions=1,max_total_integration_macs=0)
        d=s.decide()
        self.assertIsNone(d.request)
        self.assertLessEqual(s.generated,1);self.assertLessEqual(s.expansions,1)
        self.assertEqual(s.integration_macs,0)
        self.assertEqual(self.l.version,0)

    def test_attempt_limit_and_receipt_budget(self):
        s=self.session(allow_probe=True,max_attempts=1)
        q=s.decide().request
        self.deliver(s,q,self.n,outcome="blocked")
        self.assertEqual(s.decide().status,"attempt_or_receipt_budget")
        l=EvidenceLedger(self.c,max_receipts=1)
        s=RecurrentSession(self.p,l,self.obs(),self.goal,allow_probe=True)
        self.assertEqual(s.decide().status,"attempt_or_receipt_budget")

    def test_active_inspection_requires_enabled_sensor(self):
        a=ActiveInspection(self.p,self.l,self.n,self.goal,session_id="no")
        self.assertEqual(a.decide().status,"sensor_disabled");self.assertEqual(self.l.version,0)

    def test_active_inspection_no_movement_and_readiness(self):
        goal=self.clean[self.n,"A"]
        a=ActiveInspection(self.p,self.l,self.n,goal,session_id="yes",enabled=True)
        d=a.decide();q=d.request
        self.assertEqual(q.source,self.n);self.assertEqual(a.source,self.n)
        self.assertEqual(a.decide().status,"awaiting_inspection")
        r=self.receipt(q.source,q.relation,goal,request=q.request_id,
                       outcome="available",kind="independent_inspection")
        with self.assertRaises(ValueError):a.accept(replace(r,request_id="bad"))
        with self.assertRaises(ValueError):a.accept(replace(r,kind="traversal",outcome="traversed"))
        self.assertEqual(self.l.version,0)
        a.accept(r)
        ready=a.decide()
        self.assertEqual(ready.status,"evidence_path_ready")
        self.assertEqual(a.source,self.n);self.assertEqual(a.inspections,1)
        self.assertEqual(ready.plan.hypotheses[0].status,"evidence_path")

    def test_inspection_budget_and_blocked_replan(self):
        a=ActiveInspection(self.p,self.l,self.n,self.goal,session_id="budget",enabled=True,max_inspections=1)
        q=a.decide().request
        a.accept(self.receipt(q.source,q.relation,request=q.request_id,
                              outcome="blocked",kind="independent_inspection"))
        self.assertEqual(a.decide().status,"sensor_budget")
        self.assertEqual(a.inspections,1)

    def test_consolidation_requires_executed_receipts_and_invalidates(self):
        goal=self.clean[self.n,"A"]
        s=self.session(goal,allow_probe=True)
        self.assertIsNone(consolidate_traversal(s))
        q=s.decide().request;self.deliver(s,q)
        macro=consolidate_traversal(s)
        self.assertIsNotNone(macro);self.assertTrue(macro.valid(self.l))
        self.l.record(self.receipt(self.n,q.relation,outcome="blocked"))
        self.assertFalse(macro.valid(self.l))
        self.assertIsNone(consolidate_traversal(s))


if __name__=="__main__":
    unittest.main()
