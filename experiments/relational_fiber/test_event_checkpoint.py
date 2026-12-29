"""RFC11 event gating and persistence regressions."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from affordance_audit import dataset, make_world
from planning_audit import learn, measured
from predictive_affordance import AffordanceBank
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from mission_foraging import PersistentContextLearner, OutcomeMemory
from event_epistemic import EventTriggeredPlanner, DeferredEventPlanner
from connectome_checkpoint import (checkpoint_bytes, save_checkpoint, load_checkpoint,
                                   restore_bytes, _json)
from recurrent_planning import EvidenceLedger, Feedback, SearchResult, SearchBudget, PlanEdge, PathHypothesis, IntegratedPath


class EventCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(23)
        parts=[dataset(23,320+100*i,n,"rfc11-unit:"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_bin=8,min_worlds=2)

    def setUp(self):
        self.L=PersistentContextLearner(self.b,self.seed);self.M=OutcomeMemory()
        self.c,self.h,self.cue,_=make_world(23,79000,"rfc11-unit",self.m,self.u,self.f,self.b)
        self.rng=np.random.default_rng(42)

    def templates(self):
        return PersistentContextLearner(self.b,self.seed),OutcomeMemory()

    def begin(self):
        l=EvidenceLedger(self.c);t=self.L.begin(self.c,l,self.cue);snap=self.M.begin(t,l)
        return l,t,snap

    def close_one(self):
        l,t,snap=self.begin()
        a,z=next((x,p.target) for (x,r),p in self.c.proposals.items() if p.target is not None and p.target!=x)
        s=ExperienceSession(TicketRiskPlanner(self.c,t),l,measured(self.c,a,self.rng,"rfc11-unit-start"),z,t,rng=self.rng,
                            max_extra_attempts=0,max_attempts=4,max_energy=4.,allow_probe=True)
        d=s.decide();self.assertIsNotNone(d.request);q=d.request;dst=self.h[q.source,q.relation]
        s.accept(Feedback(q.request_id,q.relation,q.source,"blocked" if dst is None else "traversed",
                         measured(self.c,q.source if dst is None else dst,self.rng,"rfc11-unit-end")))
        self.M.finish(s);self.L.finish(l)
        return l

    def test_exact_empty_and_closed_world_roundtrip(self):
        for close in (False,True):
            if close:self.close_one()
            blob,digest=checkpoint_bytes(self.L,self.M)
            l,m,h=restore_bytes(blob,*self.templates(),expected_digest=digest,min_revision=self.L.revision)
            self.assertEqual((blob,digest),checkpoint_bytes(l,m));self.assertEqual(h,digest)
            self.assertEqual(l.active,self.L.active);self.assertEqual(l.protected,self.L.protected)
            if close:
                self.assertEqual(len(l.rows),1);self.assertFalse(l.rows[0][0].features.flags.writeable)
                self.assertIsNot(l.rows,self.L.rows)
                with self.assertRaises(ValueError):l.begin(self.c,EvidenceLedger(self.c),self.cue)

    def test_atomic_file_and_pending_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"memory.json"
            h,n=save_checkpoint(p,self.L,self.M)
            l,m,_=load_checkpoint(p,*self.templates(),expected_digest=h)
            self.assertEqual(p.stat().st_size,n);first=p.read_bytes()
            self.begin()
            with self.assertRaises(ValueError):save_checkpoint(p,self.L,self.M)
            self.assertEqual(p.read_bytes(),first);self.assertEqual(list(Path(d).iterdir()),[p])
            self.assertEqual(checkpoint_bytes(l,m)[0],first)

    def test_incomplete_outcome_boundary_rejected(self):
        l,t,snap=self.begin()
        self.L.finish(l)
        with self.assertRaises(ValueError):checkpoint_bytes(self.L,self.M)

    def test_checksum_version_size_and_rollback(self):
        self.close_one();blob,h=checkpoint_bytes(self.L,self.M)
        for kwargs in ({"expected_digest":"bad"},{"max_bytes":len(blob)-1},{"min_revision":2}):
            with self.assertRaises(ValueError):restore_bytes(blob,*self.templates(),**kwargs)
        env=json.loads(blob);env["version"]=2
        with self.assertRaises(ValueError):restore_bytes(_json(env),*self.templates())
        env=json.loads(blob);env["payload"]["counters"]["revision"]=3
        with self.assertRaises(ValueError):restore_bytes(_json(env),*self.templates())
        with self.assertRaises(ValueError):restore_bytes(b'{"version":1,"version":1}',*self.templates())

    def test_rehashed_invalid_state_and_wrong_config(self):
        self.close_one();blob,_=checkpoint_bytes(self.L,self.M)
        l,m=self.templates()
        l.max_experts=3
        with self.assertRaises(ValueError):restore_bytes(blob,l,m)
        for bad in ("foreign_bank","geometry","replay","active","outcome"):
            e=json.loads(blob);p=e["payload"]
            if bad=="foreign_bank":p["bank"]="bad"
            if bad=="geometry":p["rows"][0][0]["features"][0]+=1.
            if bad=="replay":p["seen"].remove(p["rows"][0][0]["events"][0])
            if bad=="active":p["active"]="not-an-expert"
            if bad=="outcome":p["outcome_worlds"]=[]
            e["sha256"]=sha256(_json(p)).hexdigest()
            with self.assertRaises(ValueError):restore_bytes(_json(e),*self.templates())

    def test_old_checkpoint_cannot_replay_actual_world(self):
        self.close_one();blob,_=checkpoint_bytes(self.L,self.M)
        l,m,_=restore_bytes(blob,*self.templates())
        ld=EvidenceLedger(self.c)
        with self.assertRaises(ValueError):l.begin(self.c,ld,self.cue)
        # Reusing a prior world's outcome ticket is independently refused.
        fresh=PersistentContextLearner(self.b,self.seed);t=fresh.begin(self.c,ld,self.cue)
        with self.assertRaises(ValueError):m.begin(t,ld)

    def test_disabled_gate_exact_single_search(self):
        l,t,snap=self.begin();a,z=next((x,p.target) for (x,r),p in self.c.proposals.items() if p.target is not None and p.target!=x)
        p=EventTriggeredPlanner(self.c,t,snap,max_events=0)
        expected=TicketRiskPlanner(self.c,t).search(l,a,z,alternatives=1)
        actual=p.search(l,a,z,alternatives=1)
        self.assertEqual(actual,expected)
        self.assertEqual(p.events,0);self.assertEqual(p.event_reasons["event_budget"],1)
        self.assertEqual(l.version,0)

    def test_periodic_gate_one_search_and_budget(self):
        l,t,snap=self.begin()
        a=next(x for x in self.c.ids if sum(self.c.proposals[x,r].target is not None for r in self.c.costs)>=2)
        z=next(x for x in self.c.ids if x!=a)
        p=EventTriggeredPlanner(self.c,t,snap,policy="periodic",period=1,max_events=1)
        result=SearchResult("no_candidate",(),2,3,4,False,5,False,1)
        with patch.object(TicketRiskPlanner,"search",return_value=result) as search:
            self.assertIs(p.search(l,a,z,alternatives=1),result)
            self.assertEqual(search.call_count,1);self.assertEqual(search.call_args.kwargs["alternatives"],2)
            self.assertIs(p.search(l,a,z,alternatives=1),result)
            self.assertEqual(search.call_count,2);self.assertEqual(search.call_args.kwargs["alternatives"],1)
        self.assertEqual(p.events,1);self.assertEqual(p.event_macs,5);self.assertEqual(l.version,0)

    def test_no_event_on_suspended_or_tight_budget(self):
        l,t,snap=self.begin();a,z=self.c.ids[:2];p=EventTriggeredPlanner(self.c,t,snap,policy="periodic",period=1)
        result=SearchResult("no_candidate",(),0,0,0,False,0,False,0)
        with patch.object(p.monitor,"update",return_value=True),patch.object(TicketRiskPlanner,"search",return_value=result) as s:
            p.search(l,a,z,alternatives=1);self.assertEqual(s.call_args.kwargs["alternatives"],1)
        with patch.object(TicketRiskPlanner,"search",return_value=result) as s:
            p.search(l,a,z,alternatives=1,budget=SearchBudget(max_steps=1));self.assertEqual(s.call_args.kwargs["alternatives"],1)
        self.assertEqual(p.events,0);self.assertEqual(p.event_reasons["suspended"],1)
        self.assertEqual(p.event_reasons["no_room"],1)

    def _controlled_paths(self,l):
        a=self.c.ids[0];z=self.c.ids[-1];r,s=list(self.c.costs)[:2]
        def path(relation):
            return PathHypothesis((PlanEdge(a,relation,z,"geometric_candidate"),),2.,1.,1,
               IntegratedPath(1,0.,0.,1,"consistent"),"geometric_candidate",self.c.scope,l.version)
        return a,z,path(r),path(s)

    def test_deferred_charges_both_searches_and_preserves_baseline(self):
        l,t,snap=self.begin();a,z,x,y=self._controlled_paths(l)
        planner=DeferredEventPlanner(self.c,t,snap)
        base=SearchResult("plan",(x,),4,5,6,False,7,False,2)
        more=SearchResult("no_candidate",(),2,3,4,False,5,False,1)
        b=SearchBudget(max_steps=4,max_expansions=10,max_generated=20,max_potential_scans=30,max_integration_macs=40)
        with patch.object(planner,"_after_baseline",return_value="trigger"),patch.object(TicketRiskPlanner,"search",side_effect=[base,more]) as s:
            result=planner.search(l,a,z,alternatives=1,budget=b)
        second=s.call_args_list[1].kwargs["budget"]
        self.assertEqual((second.max_expansions,second.max_generated,second.max_potential_scans,second.max_integration_macs),(6,15,24,33))
        self.assertEqual(result.hypotheses,(x,));self.assertEqual((result.expansions,result.generated,result.potential_scans,result.integration_macs),(6,8,10,12))
        self.assertEqual(planner.events,1);self.assertEqual(l.version,0)

    def test_deferred_uses_real_baseline_and_bounded_alternative(self):
        l,t,snap=self.begin();a,z,x,y=self._controlled_paths(l)
        planner=DeferredEventPlanner(self.c,t,snap)
        base=SearchResult("plan",(x,),1,2,3,False,4,False,1)
        more=SearchResult("plan",(x,y),1,2,3,False,4,False,1)
        with patch.object(planner,"_after_baseline",return_value="trigger"),patch.object(TicketRiskPlanner,"search",side_effect=[base,more]), \
             patch.object(planner,"_path_risk",return_value=.1),patch.object(planner,"_value",side_effect=[2.,0.]):
            result=planner.search(l,a,z,alternatives=1)
        self.assertEqual(result.hypotheses,(y,x));self.assertEqual(planner.event_switches,1)
        self.assertEqual(planner.switches,1);self.assertEqual(l.version,0)
        # With no remaining expansion budget, the second search is forbidden.
        b=SearchBudget(max_expansions=1);planner=DeferredEventPlanner(self.c,t,snap)
        with patch.object(TicketRiskPlanner,"search",return_value=base) as s:
            self.assertIs(planner.search(l,a,z,alternatives=1,budget=b),base)
            self.assertEqual(s.call_count,1)
        self.assertEqual(planner.event_reasons["no_room"],1)

    def test_checkpoint_returns_independent_learner(self):
        self.close_one();blob,digest=checkpoint_bytes(self.L,self.M)
        l,m,_=restore_bytes(blob,*self.templates())
        l.contexts[l.seed].updates+=1;m.worlds.add("unit:mutation")
        self.assertEqual(checkpoint_bytes(self.L,self.M),(blob,digest))


if __name__=="__main__":unittest.main()
