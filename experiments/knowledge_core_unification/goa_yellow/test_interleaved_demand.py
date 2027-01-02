"""Dynamic guard activation without replaying closed path prefixes."""
from dataclasses import replace
import os
import unittest

from .extraction import ExtractionBudget,extend_view,verify_current_view
from .path_extraction import PathSpec
from .demand_engine import ProductDemand
from .interleaved_demand import InterleavedDemand
from .test_extraction import FixtureMap,Role,Fact
from .test_path_extraction import plan
from .test_demand_engine import head_seed
from .benchmark_extraction import load_core
from .benchmark_budgeted_recurrent import long_fixture
from .benchmark_path_extraction import BASE,oracle_class,proof_class
from .hkb_direct import bind_hkb_read
from .demand_read import demand_read_hkb


class InterleavedGuardTests(unittest.TestCase):
    def setUp(self):
        roles=tuple(Role(r,"N","N",False) for r in ("r","s","t","h"))+(Role("g","N","N"),)
        facts=(Fact("ab","ctx","a","r","b","1"),Fact("bc","ctx","b","s","c","2"),
               Fact("cd","ctx","c","t","d","3"),Fact("ag","ctx","a","g","d","4"))
        self.world=FixtureMap({x:"N" for x in "abcd"},roles,facts)
        self.p=plan(self.world,(PathSpec("short",("r","s")),
                               PathSpec("long",("r","s","t"),("g","d"))))
        self.b=ExtractionBudget(max_work_units=10000)
        self.view=head_seed(self.world,self.p,self.b)

    def advance_slot(self,e,view,key):
        x=extend_view(self.world,view,(key,),self.b,owner="owner")
        s=e.advance(x.view,10000,requested=(key,))
        return x.view,s

    def test_late_guard_wakes_only_new_child_of_prior_terminal(self):
        wait=ProductDemand(self.p).advance(self.view,10000)
        self.assertEqual(wait.pending,(("a","g"),))
        e=InterleavedDemand(self.p)
        a=e.advance(self.view,10000)
        self.assertEqual(set(a.pending),{("a","g"),("a","r")})
        v,b=self.advance_slot(e,self.view,("a","r"))
        self.assertEqual(set(b.pending),{("a","g"),("b","s")})
        v,c=self.advance_slot(e,v,("b","s"))
        self.assertEqual(c.pending,(("a","g"),))
        self.assertFalse(c.closed)  # unresolved guard prevents positive closure
        v,d=self.advance_slot(e,v,("a","g"))
        self.assertEqual(d.pending,(("c","t"),))
        self.assertEqual(d.cost.activation_wakes,1)
        self.assertEqual(d.cost.scheduled_transitions,1)
        v,f=self.advance_slot(e,v,("c","t"))
        self.assertTrue(f.closed)
        self.assertTrue(verify_current_view(self.world,v,self.b,owner="owner").ok)

    def test_same_slot_guard_and_body_consumers_share_one_closure(self):
        p=replace(self.p,paths=(PathSpec("body",("g","t")),
                               PathSpec("guarded",("r","s"),("g","d"))))
        v=head_seed(self.world,p,self.b)
        e=InterleavedDemand(p,emit_deltas=True,materialize_pending=False)
        a=e.advance(v,10000)
        self.assertEqual(a.pending_count,1)
        delta=e.pending_priority(("a","g"))
        self.assertEqual(delta.phase,"guards")
        self.assertEqual(delta.waiting_count,2)
        self.assertEqual(delta.max_depth,1)
        v,b=self.advance_slot(e,v,("a","g"))
        self.assertEqual(b.pending_count,2)
        self.assertTrue(e.is_pending(("a","r")))
        self.assertTrue(e.is_pending(("d","t")))
        removed=[d for d in e.drain_pending_deltas() if d.kind=="remove"]
        self.assertEqual(len(removed),1)
        self.assertEqual(removed[0].key,("a","g"))

    def test_early_actual_body_conflict_with_other_guard_pending(self):
        self.world.schema["r"]=replace(self.world.schema["r"],functional=True)
        other=Fact("ax","ctx","a","r","c","other")
        self.world.records[other.key]=other
        self.world.index["ctx","a","r"]=(self.world.records["ab"],other)
        e=InterleavedDemand(self.p)
        a=e.advance(self.view,10000)
        self.assertIn(("a","g"),a.pending)
        v,b=self.advance_slot(e,self.view,("a","r"))
        self.assertTrue(b.conflict)
        self.assertFalse(b.closed)
        self.assertIn(("a","g"),b.pending)
        self.assertTrue(verify_current_view(self.world,v,self.b,owner="owner").ok)

    def test_guard_missing_is_not_active_or_negative(self):
        self.world.index["ctx","a","g"]=()
        e=InterleavedDemand(self.p)
        e.advance(self.view,10000)
        v,a=self.advance_slot(e,self.view,("a","g"))
        self.assertFalse(a.conflict)
        self.assertEqual(a.pending,(("a","r"),))
        v,b=self.advance_slot(e,v,("a","r"))
        v,c=self.advance_slot(e,v,("b","s"))
        self.assertTrue(c.closed)
        self.assertNotIn(("c","t"),{(s.subject,s.predicate) for s in v.slots})

    def test_cap_sweep_and_monotone_prior(self):
        full=InterleavedDemand(self.p).advance(self.view,10000)
        for cap in range(full.cost.work_units):
            s=InterleavedDemand(self.p).advance(self.view,cap)
            self.assertLessEqual(s.cost.work_units,cap)
            self.assertFalse(s.closed)
        e=InterleavedDemand(self.p,trusted_updates=True)
        a=e.advance(self.view,10000)
        x=extend_view(self.world,self.view,a.pending,self.b,owner="owner")
        bad=e.advance(x.view,10000,requested=a.pending,previous_view=replace(self.view))
        self.assertEqual(bad.status,"invalid_monotone_view")


class ActualInterleavedGuardTests(unittest.TestCase):
    def test_actual_mixed_guard_oracle_and_caps(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        core=load_core(path);binding=bind_hkb_read(core.read)
        for kind in ("long_guarded","long_conflict","long_shared"):
            w,ls,q,p=long_fixture(core,kind,56000)
            expected=oracle_class(core.read(w,ls,p.context,q.subject,budget=4096))
            for cap in (128,512,1024,4096,100000):
                r=demand_read_hkb(binding,w,q,ls,owner=p.owner,context=p.context,
                                  budget=cap,shape=BASE,guard_mode="interleaved",
                                  mode="lease",proof_reserve=(1,3))
                got=proof_class(r.result)
                self.assertLessEqual(r.work_units,cap)
                self.assertTrue(got[0]=="unresolved" or got==expected,(kind,cap,got))
                if cap==100000:self.assertEqual(got,expected,(kind,r.stop))
                if got[0]!="unresolved":
                    self.assertTrue(r.final_verified and (r.demand_closed or r.demand_conflict))
                    self.assertEqual(r.proof_evaluations,1)


if __name__=="__main__":
    unittest.main()
