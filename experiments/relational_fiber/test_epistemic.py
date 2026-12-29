"""RFC-08: evidence provenance, pooled plasticity and physical acquisition."""
from dataclasses import replace
import unittest
import numpy as np

from affordance_audit import dataset, make_world, observations
from plasticity_audit import observed_trial, shifted_world
from planning_audit import learn, measured
from predictive_affordance import AffordanceBank, AffordancePlanner, _features
from epistemic_geometry import EpistemicLearner, ExperienceRow, fit_sparse, select_replay
from experience_acquisition import ExperienceSession, select_frontier, TicketRiskPlanner
from recurrent_planning import EvidenceLedger, EdgeReceipt, Feedback, SearchBudget, GeometricPlanner
from emergent_roles import _frozen


class EpistemicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(17)
        parts=[dataset(17,100+100*i,n,"rfc08-unit-"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_bin=8,min_worlds=2)
        cls.parts=[tuple(ExperienceRow(s,_frozen(_features(cls.b,s.relation,s.source,s.cue))) for s in p) for p in parts]
    def setUp(self):
        self.p=EpistemicLearner(self.b,self.seed,parts=(8,4,4),fit_every=4,tournament=8,min_edges=12,min_worlds=3)
    def world(self,n,phase="original"):
        c,h,cue,_=shifted_world(17,60000+n,self.m,self.u,self.f,self.b,phase)
        return c,h,cue,EvidenceLedger(c)
    def step(self,n,phase="original",sparse=False):
        c,h,cue,l=self.world(n,phase);ticket=self.p.begin(c,l,cue)
        if sparse:
            # One physically contiguous random walk for the unit test.
            node=c.ids[n%len(c.ids)]
            for j in range(4):
                r=tuple(c.costs)[j%len(c.costs)];d=h[node,r]
                l.record(EdgeReceipt(c.scope,f"{c.world}:u:{j}","unit",node,r,node if d is None else d,
                                     "blocked" if d is None else "traversed"))
                if d is not None:node=d
        else:observed_trial(c,h,l,c.world+":unit")
        return ticket,self.p.finish(l),c,l
    def test_ticket_frozen_before_observations(self):
        c,h,cue,l=self.world(0);t=self.p.begin(c,l,cue)
        before=t.snapshot.predict(self.b,"A",c.anchors[0],cue)
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
        observed_trial(c,h,l,c.world+":unit");out=self.p.finish(l)
        self.assertEqual(out.rows,len(c.proposals))
        self.assertEqual(t.snapshot.predict(self.b,"A",c.anchors[0],cue),before)
        self.assertEqual(t.snapshot.revision,0)
        with self.assertRaises(TypeError):t.values["x","A"]=None
    def test_replay_world_rejected(self):
        _,_,c,l=self.step(1)
        with self.assertRaises(ValueError):self.p.begin(c,EvidenceLedger(c),np.zeros(self.b.dim))
    def test_preexisting_receipt_rejected(self):
        c,h,cue,l=self.world(2);observed_trial(c,h,l,c.world+":unit")
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
    def test_wrong_ledger_rejected(self):
        c,h,cue,l=self.world(3);self.p.begin(c,l,cue)
        with self.assertRaises(ValueError):self.p.finish(EvidenceLedger(c))
    def test_global_event_replay_even_unused(self):
        _,_,_,old=self.step(4)
        c,h,cue,l=self.world(5);self.p.begin(c,l,cue);l.start(next(iter(old.used_events)))
        with self.assertRaises(ValueError):self.p.finish(l)
    def test_operator_fitting_event_cannot_enter_tournament(self):
        c,h,cue,l=self.world(50);event=next(iter(self.b.seen_events))
        with self.assertRaises(ValueError):l.start(event)
        l=EvidenceLedger(c,prior_ids={event});self.p.begin(c,l,cue)
        with self.assertRaises(ValueError):self.p.finish(l)
        self.assertEqual(self.p.revision,0)
        self.assertFalse(self.p.history[self.p.seed])
    def test_conflict_is_never_label(self):
        c,h,cue,l=self.world(6);self.p.begin(c,l,cue);node=c.ids[0];r="A"
        l.record(EdgeReceipt(c.scope,"u8:a","unit",node,r,c.ids[1],"traversed"))
        l.record(EdgeReceipt(c.scope,"u8:b","unit",node,r,node,"blocked"))
        out=self.p.finish(l);self.assertEqual(out.rows,0);self.assertTrue({"u8:a","u8:b"}<=self.p.seen)
    def test_repeated_traversal_counts_once(self):
        c,h,cue,l=self.world(7);self.p.begin(c,l,cue);node=c.ids[0]
        for j in range(4):l.record(EdgeReceipt(c.scope,f"u8:repeat:{j}","unit",node,"A",node,"blocked"))
        out=self.p.finish(l);self.assertEqual(out.rows,1)
        self.assertTrue(all(x.n==1 for x in out.scores.values()))
    def test_one_primary_label_not_correlated_targets(self):
        _,out,_,_=self.step(8)
        self.assertEqual(out.rows,next(iter(out.scores.values())).n)
    def test_no_evidence_ages_and_suspends(self):
        for i in range(8):
            c,h,cue,l=self.world(20+i);self.p.begin(c,l,cue);self.p.finish(l)
        self.assertIsNone(self.p.active)
    def test_stationary_sparse_support_pools_across_worlds(self):
        # Sparse batches each with <=8 distinct primary labels, never 24.
        for i in range(12):
            c,h,cue,l=self.world(100+i);self.p.begin(c,l,cue)
            # Controlled unit-only independent observed trials; audit uses only
            # continuous feedback. Sample 8 deterministic actions per world.
            rng=np.random.default_rng(i);keys=list(c.proposals)
            for j in rng.choice(len(keys),8,replace=False):
                n,r=keys[int(j)];d=h[n,r]
                l.record(EdgeReceipt(c.scope,f"{c.world}:k:{j}","unit",n,r,n if d is None else d,
                                     "blocked" if d is None else "traversed"))
            out=self.p.finish(l);self.assertEqual(out.rows,8)
        self.assertEqual(self.p.active,self.p.seed)
    def test_drift_suspend_then_seed_recall(self):
        for i in range(5):self.step(200+i)
        for i in range(6):self.step(220+i,"reversed")
        self.assertIsNone(self.p.active)
        self.assertGreater(self.p.regime,0)
        for i in range(12):self.step(240+i)
        self.assertEqual(self.p.active,self.p.seed)
    def test_fit_sparse_grouped_and_shared(self):
        expert=fit_sparse(self.b,self.parts)
        self.assertIn("nominal",expert.heads)
        self.assertEqual(set(expert.heads["nominal"].relations),set(self.b.relations))
        self.assertEqual(len(expert.events),sum(len(r.sample.events) for p in self.parts for r in p))
        x=self.parts[0][0]
        q=expert.estimates(x.features,x.sample.relation)
        self.assertTrue(q["nominal"].probability is None or 0<=q["nominal"].probability<=1)
        with self.assertRaises(ValueError):expert.heads["nominal"].coeff.flags.writeable=True
    def test_fit_sparse_leakage_rejected(self):
        with self.assertRaises(ValueError):fit_sparse(self.b,(self.parts[0],self.parts[0],self.parts[2]))
        r=self.parts[0][0]
        other=replace(r,sample=replace(r.sample,world="fake-world"))
        with self.assertRaises(ValueError):fit_sparse(self.b,(self.parts[0],(other,)+self.parts[1],self.parts[2]))
    def test_sparse_invalid_feature_rejected(self):
        r=replace(self.parts[0][0],features=np.full(10,np.nan))
        with self.assertRaises(ValueError):fit_sparse(self.b,((r,)+self.parts[0][1:],self.parts[1],self.parts[2]))
    def test_replay_cap_unique_existing_rows(self):
        rows=self.parts[0]
        chosen=select_replay(rows,24)
        self.assertEqual(len(chosen),24)
        self.assertEqual(len({id(r) for r in chosen}),24)
        self.assertTrue(all(any(r is q for q in rows) for r in chosen))
        self.assertGreater(len({r.sample.world for r in chosen}),1)
    def test_candidate_future_evidence_required(self):
        for i in range(24):self.step(300+i,"reversed")
        if len(self.p.experts)==1:
            for i in range(8):self.step(340+i,"reversed")
        self.assertTrue(set(self.p.experts)-{self.p.seed})
        # At time of birth the candidate starts without any future scores,
        # directly witnessed in a separate run below.
        q=EpistemicLearner(self.b,self.seed,parts=(8,4,4),fit_every=4,tournament=8,min_edges=12,min_worlds=3)
        self.p=q;birth=None
        for i in range(32):
            _,out,_,_=self.step(400+i,"reversed")
            if out.candidate:
                birth=out.candidate;break
        self.assertIsNotNone(birth);self.assertEqual(len(q.history[birth]),0);self.assertNotEqual(q.active,birth)
    def test_resource_arbitration_uses_past_support(self):
        self.assertEqual(self.p.acquisition_quota(12),12)
        for i in range(6):self.step(800+i)
        self.assertEqual(self.p.acquisition_quota(12),3)
        for i in range(6):self.step(820+i,"reversed")
        self.assertEqual(self.p.acquisition_quota(12),12)
    def test_novelty_frontier_is_deterministic(self):
        c,h,cue,l=self.world(850);t=self.p.begin(c,l,cue)
        q=select_frontier(c,l,c.ids[0],t,SearchBudget(),mode="novelty")
        self.assertEqual(q,select_frontier(c,l,c.ids[0],t,SearchBudget(),mode="novelty"))
    def test_feature_reuse_bound(self):
        for i in range(20):self.step(500+i,"reversed")
        c,h,cue,l=self.world(550);before=self.p.feature_calls;old=self.p.expert_scores
        t=self.p.begin(c,l,cue)
        self.assertEqual(self.p.feature_calls-before,len(c.proposals))
        self.assertEqual(self.p.expert_scores-old,len(c.proposals)*len(self.p.experts))
        self.assertTrue(all(v.leverage>=0 and v.disagreement>=0 for v in t.values.values()))
    def test_budget_fails_closed(self):
        c,h,cue,l=self.world(9);self.p.max_keys=1
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
        self.assertIsNone(self.p._pending)
    def test_inspection_is_not_training_traversal(self):
        c,h,cue,l=self.world(10);self.p.begin(c,l,cue)
        a=c.ids[0];l.record(EdgeReceipt(c.scope,"u8:inspection","unit",a,"A",a,"blocked",kind="independent_inspection"))
        self.assertEqual(self.p.finish(l).rows,0)


class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(41)
        parts=[dataset(41,100+100*i,n,"rfc08:acq"+str(i),cls.m,cls.u,cls.f,cls.b)[0] for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_worlds=2,min_bin=8)
    def setUp(self):
        self.c,self.hidden,self.cue,_=make_world(41,99000,"acq",self.m,self.u,self.f,self.b)
        self.l=EvidenceLedger(self.c);self.p=EpistemicLearner(self.b,self.seed)
        self.t=self.p.begin(self.c,self.l,self.cue);self.rng=np.random.default_rng(59)
        self.a=self.c.ids[0];self.j=0
        self.budget=SearchBudget(max_steps=4,max_unknown=4,max_expansions=64,max_generated=128,max_energy=4.)
    def receipt(self,a,r,d=None,blocked=False):
        self.j+=1;self.l.record(EdgeReceipt(self.c.scope,f"u8:acq:{self.j}","unit",a,r,a if blocked else d,
                                           "blocked" if blocked else "traversed"))
    def session(self,*,goal=None,extra=3,attempts=8,allow=True):
        return ExperienceSession(GeometricPlanner(self.c),self.l,measured(self.c,self.a,self.rng,"u8:start"),
                                 self.a if goal is None else goal,self.t,mode="epistemic",rng=self.rng,max_extra_attempts=extra,
                                 allow_probe=allow,max_attempts=attempts,max_energy=float(attempts),budget=self.budget)
    def feedback(self,s,request,d=None):
        self.j+=1;dst=request.source if d is None else d
        return s.accept(Feedback(request.request_id,request.relation,request.source,
                                 "blocked" if d is None else "traversed",measured(self.c,dst,self.rng,f"u8:feedback:{self.j}")))
    def test_ticket_score_reuse_exact_rfc06(self):
        p=TicketRiskPlanner(self.c,self.t);reference=AffordancePlanner(self.c,self.t.snapshot,self.cue)
        self.assertEqual(p.risks,reference.risks)
        self.assertEqual(p.scores,reference.scores)
        for goal in self.c.ids[1:4]:
            self.assertEqual(p.search(self.l,self.a,goal,alternatives=1),reference.search(self.l,self.a,goal,alternatives=1))
        self.assertEqual(p.score_operator_macs,0);self.assertEqual(p.shared_scores,len(self.c.proposals))
    def test_ticket_no_active_is_flat(self):
        self.p.active=None
        c,h,cue,_=make_world(41,99888,"acq-none",self.m,self.u,self.f,self.b);l=EvidenceLedger(c)
        # use fresh learner because the original test ticket remains pending.
        learner=EpistemicLearner(self.b,self.seed);learner.active=None;t=learner.begin(c,l,cue)
        p=TicketRiskPlanner(c,t);flat=GeometricPlanner(c)
        self.assertEqual(p.search(l,c.ids[0],c.ids[-1],alternatives=1),flat.search(l,c.ids[0],c.ids[-1],alternatives=1))
    def test_frontier_no_receipt_or_movement(self):
        q=select_frontier(self.c,self.l,self.a,self.t,self.budget,rng=self.rng)
        self.assertIsNotNone(q.choice);self.assertEqual(q.choice.source,self.a);self.assertEqual(q.choice.prefix,())
        self.assertEqual(self.l.version,0)
    def test_observed_only_prefix(self):
        b=self.c.ids[1];self.receipt(self.a,"A",b);self.receipt(self.a,"B",blocked=True)
        q=select_frontier(self.c,self.l,self.a,self.t,self.budget,rng=self.rng)
        self.assertEqual(q.choice.source,b);self.assertEqual(len(q.choice.prefix),1)
        self.assertEqual(q.choice.prefix[0].evidence,"observed")
    def test_no_unknown_if_all_blocked(self):
        for r in self.c.costs:self.receipt(self.a,r,blocked=True)
        q=select_frontier(self.c,self.l,self.a,self.t,self.budget,rng=self.rng);self.assertIsNone(q.choice)
    def test_conflicted_arc_not_frontier_or_prefix(self):
        self.receipt(self.a,"A",self.c.ids[1]);self.receipt(self.a,"A",blocked=True)
        self.receipt(self.a,"B",blocked=True)
        self.assertIsNone(select_frontier(self.c,self.l,self.a,self.t,self.budget,rng=self.rng).choice)
    def test_budget_zero_and_energy(self):
        for b in (replace(self.budget,max_expansions=0),replace(self.budget,max_energy=0.),replace(self.budget,max_unknown=0)):
            self.assertIsNone(select_frontier(self.c,self.l,self.a,self.t,b,rng=self.rng).choice)
    def test_uniform_probabilities_and_determinism(self):
        q=select_frontier(self.c,self.l,self.a,self.t,self.budget,mode="uniform",rng=np.random.default_rng(1))
        z=select_frontier(self.c,self.l,self.a,self.t,self.budget,mode="uniform",rng=np.random.default_rng(1))
        self.assertEqual(q,z);self.assertAlmostEqual(q.choice.probability,.5)
    def test_foreign_ticket_rejected(self):
        with self.assertRaises(ValueError):select_frontier(self.c,self.l,self.a,replace(self.t,scope="foreign"),self.budget,rng=self.rng)
    def test_no_exploration_before_goal(self):
        s=self.session(goal=self.c.ids[1])
        with self.assertRaises(ValueError):s.explore()
    def test_goal_latched_actual_feedback(self):
        s=self.session();self.assertEqual(s.decide().status,"goal_observed")
        v=self.l.version;d=s.explore();self.assertEqual(self.l.version,v)
        self.assertEqual(s.explore().status,"awaiting_observation")
        dst=self.c.ids[1];self.feedback(s,d.request,dst)
        self.assertEqual(s.node,dst);self.assertEqual(s.goal_attempts,0);self.assertEqual(len(s.history),1)
        with self.assertRaises(ValueError):s.decide()
    def test_blocked_probe_spends_and_never_repeats(self):
        s=self.session();s.decide();d=s.explore();self.feedback(s,d.request)
        self.assertEqual(s.node,self.a);self.assertEqual(s.energy,1.)
        nxt=s.explore();self.assertIsNotNone(nxt.request);self.assertNotEqual(d.request.relation,nxt.request.relation)
    def test_max_extra_and_total_caps(self):
        s=self.session(extra=1,attempts=1);s.decide();d=s.explore();self.feedback(s,d.request,self.c.ids[1])
        self.assertEqual(s.explore().status,"acquisition_budget")
    def test_no_probe_permission(self):
        s=self.session(allow=False);s.decide();self.assertEqual(s.explore().status,"acquisition_disabled")
    def test_selected_prefix_followed_contiguously(self):
        b=self.c.ids[1];self.receipt(self.a,"A",b);self.receipt(self.a,"B",blocked=True)
        s=self.session();s.decide();d=s.explore();self.assertEqual(d.request.kind,"observed_step")
        self.feedback(s,d.request,b);q=s.explore()
        self.assertEqual(q.request.source,b);self.assertEqual(q.request.kind,"probe");self.assertEqual(len(s.choices),1)


if __name__=="__main__":unittest.main()
