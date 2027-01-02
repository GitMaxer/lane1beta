"""Path-plan closure, product-state sharing and independent slot oracles."""
from dataclasses import replace
from hashlib import sha256
import os
import random
import unittest

from .extraction import (ExtractionBudget, StaleSnapshot, verify_current_view)
from .path_extraction import PathPlan, PathSpec, PlanLimits, extract_path_view
from .test_extraction import FixtureMap, Role, Fact, sample, slots
from .benchmark_extraction import load_core


def plan(world, paths, *, subject="a", head="h"):
    return PathPlan("owner", world.version, "ctx", subject, head, tuple(paths),
                    world.scope_versions.get("ctx", ""))


def actual_slot_oracle(facts, roles, subject, head, paths):
    """Independent exhaustive scan in tests only; GOA never does this."""
    by_role = {r.name:r for r in roles}
    observed = {}
    def read(obj, role):
        fs = tuple(f for f in facts if (f.scope, f.subject, f.role) == ("ctx", obj, role))
        values = {f.obj for f in fs}
        status = ("missing" if not fs else "conflict" if by_role[role].functional
                  and len(values) > 1 else "observed")
        observed[obj, role] = (status, {f.key for f in fs})
        return fs, status
    _, status = read(subject, head)
    if status == "conflict":
        return observed
    for p in paths:
        if p.guard:
            rows, status = read(subject, p.guard[0])
            if status != "observed" or p.guard[1] not in {f.obj for f in rows}:
                continue
        frontier = {subject}
        for role in p.chain:
            nxt = set()
            for obj in frontier:
                rows, status = read(obj, role)
                if status == "observed":
                    nxt.update(f.obj for f in rows)
            frontier = nxt
    return observed


class PathExtractionTests(unittest.TestCase):
    def setUp(self):
        self.world, self.facts = sample()
        self.budget = ExtractionBudget(max_work_units=10000)

    def verify(self, view):
        return verify_current_view(self.world, view, self.budget, owner="owner")

    def pull(self, paths, budget=None, limits=None, **kwargs):
        return extract_path_view(self.world, plan(self.world, paths, **kwargs),
                                 budget or self.budget, owner="owner",
                                 limits=limits or PlanLimits())

    def test_conflict_closure_stops_only_conflicting_path(self):
        result = self.pull((PathSpec("law", ("r", "s")),))
        self.assertTrue(result.complete)
        self.assertFalse(result.view.complete)
        self.assertEqual(result.conflict_slots, (("a", "r"),))
        self.assertEqual(slots(result.view)["a", "r"].edge_ids, ("a-r-b", "a-r-c"))
        self.assertEqual(slots(result.view)["a", "h"].status, "missing")
        self.assertNotIn(("b", "s"), slots(result.view))
        self.assertNotIn(("a", "u"), slots(result.view))
        self.assertEqual(result.view.cost.lookups, 2)
        self.assertTrue(self.verify(result.view).ok)

    def test_active_guard_and_exact_ordered_role_path(self):
        self.world.index["ctx", "a", "r"] = (self.facts[0],)
        result = self.pull((PathSpec("active", ("r", "s"), ("r", "b")),
                            PathSpec("inactive", ("u", "s"), ("r", "c"))))
        self.assertTrue(result.complete)
        self.assertEqual(result.active_paths, ("active",))
        self.assertEqual(result.inactive_paths, ("inactive",))
        self.assertEqual(result.view.cost.lookups, 3)  # head, r guard/body, b.s
        self.assertEqual(result.cache_hits, 2)
        self.assertEqual(slots(result.view)["b", "s"].edge_ids, ("b-s-d",))
        self.assertNotIn(("a", "u"), slots(result.view))
        self.assertTrue(self.verify(result.view).ok)

    def test_prefix_and_repeated_role_slot_cache(self):
        entities = {x:"N" for x in "abcd"}
        roles = tuple(Role(r,"N","N",False) for r in ("r","s","t","h"))
        facts = (Fact("ab","ctx","a","r","b","1"),
                 Fact("ba","ctx","b","r","a","2"),
                 Fact("bs","ctx","b","s","c","3"),
                 Fact("bt","ctx","b","t","d","4"))
        self.world = FixtureMap(entities, roles, facts)
        paths = (PathSpec("one",("r","s")), PathSpec("two",("r","t")),
                 PathSpec("cycle",("r","r","r")))
        result = self.pull(paths)
        self.assertTrue(result.complete)
        self.assertEqual(result.trie_nodes, 5)  # shared first r; s,t,r,r
        self.assertEqual(result.cache_hits, 1)  # a.r in repeated cycle
        self.assertEqual(result.view.cost.lookups, 5)
        self.assertEqual({e.id for e in result.view.edges}, {"ab","ba","bs","bt"})
        self.assertTrue(self.verify(result.view).ok)

    def test_open_world_missing_and_decisive_head_conflict(self):
        self.world.index["ctx", "a", "r"] = (self.facts[0],)
        self.world.index["ctx", "b", "s"] = ()
        result = self.pull((PathSpec("law", ("r","s")),))
        self.assertTrue(result.complete)
        self.assertEqual(slots(result.view)["b","s"].status, "missing")
        self.assertEqual(len(result.view.edges), 1)
        h1 = Fact("h1","ctx","a","h","d","1")
        h2 = Fact("h2","ctx","a","h","e","2")
        self.world.records.update({h1.key:h1,h2.key:h2})
        self.world.index["ctx","a","h"] = (h1,h2)
        conflict = self.pull((PathSpec("law", ("r","s")),))
        self.assertTrue(conflict.complete)
        self.assertEqual(conflict.status, "head_conflict")
        self.assertEqual(conflict.view.cost.lookups, 1)
        self.assertEqual(set(slots(conflict.view)), {("a","h")})

    def test_zero_and_pooled_caps_no_false_slot_closure(self):
        self.world.index["ctx", "a", "r"] = (self.facts[0],)
        paths=(PathSpec("law",("r","s")),)
        full = self.pull(paths)
        self.assertTrue(full.complete)
        for cap in range(full.work_units+1):
            before=len(self.world.calls)
            p = self.pull(paths, replace(self.budget,max_work_units=cap))
            self.assertLessEqual(p.work_units,cap)
            self.assertTrue(self.verify(p.view).ok, (cap,p.status))
            if cap==0:
                self.assertEqual(p.work_units,0)
                self.assertEqual(p.view.cost.lookups,0)
                self.assertEqual(len(self.world.calls)-before,0)
            if cap<full.work_units:
                self.assertFalse(p.complete, (cap,p.status))
            for s in p.view.slots:
                if s.status=="truncated":
                    self.assertEqual(s.edge_ids,())
        exact = self.pull(paths, replace(self.budget,max_work_units=full.work_units))
        self.assertEqual(exact.receipt,full.receipt)

    def test_oversized_path_slot_not_inspected(self):
        class Trap:
            def __getattribute__(self, _):
                raise AssertionError("oversized slot row inspected")
        self.world.index["ctx","a","r"]=(Trap(),)*100000
        r=self.pull((PathSpec("law",("r","s")),),replace(self.budget,max_rows=1))
        self.assertFalse(r.complete)
        self.assertEqual(r.view.cost.rows_inspected,0)
        self.assertEqual(r.view.cost.rows_skipped_before_inspection,100000)
        self.assertEqual(slots(r.view)["a","r"].status,"truncated")

    def test_state_shape_and_stale_guards(self):
        r=self.pull((PathSpec("law",("r","s")),),limits=PlanLimits(max_states=0))
        self.assertFalse(r.complete)
        self.assertEqual(r.plan_cost.state_steps,0)
        self.assertEqual(r.view.cost.lookups,1)
        bad=self.pull((PathSpec("law",("r","s"),fit_versions=(("ctx","old"),)),))
        self.assertFalse(bad.complete)
        self.assertEqual(bad.stale_paths,("law",))
        self.assertEqual(bad.view.cost.lookups,1)
        with self.assertRaises(StaleSnapshot):
            extract_path_view(self.world,replace(plan(self.world,()),generation="old"),
                              self.budget,owner="owner")
        r=self.pull((PathSpec("law",("s","r")),))
        self.assertFalse(r.complete)
        self.assertIn("ill_typed_path",r.status)
        self.assertNotIn(("a","s"),slots(r.view))

    def test_random_product_state_closure_against_scan_oracle(self):
        for seed in range(60):
            rng=random.Random(seed+8100)
            entities={str(i):"N" for i in range(10)}
            roles=(Role("r","N","N",False),Role("s","N","N",True),
                   Role("t","N","N",False),Role("h","N","N",True),
                   Role("g","N","N",True))
            facts=tuple(Fact(f"k{i:03}",rng.choice(("ctx","ctx","other")),
                             str(rng.randrange(10)),rng.choice(("r","s","t","h","g")),
                             str(rng.randrange(10)),str(rng.randrange(3)))
                        for i in range(75))
            paths=(PathSpec("p1",("r","s","r")),PathSpec("p2",("r","t")),
                   PathSpec("p3",("t","r","t"),("g","1")))
            world=FixtureMap(entities,roles,facts)
            q=plan(world,paths,subject="0")
            result=extract_path_view(world,q,self.budget,owner="owner")
            oracle=actual_slot_oracle(facts,roles,"0","h",paths)
            self.assertTrue(result.complete,(seed,result.status))
            self.assertEqual({(s.subject,s.predicate):(s.status,set(s.edge_ids))
                              for s in result.view.slots},oracle,seed)
            self.assertTrue(verify_current_view(world,result.view,self.budget,owner="owner").ok)


class ActualHKBPathPlanTests(unittest.TestCase):
    def test_pinned_actual_map_guard_revision_and_read_only(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        core=load_core(path)
        world,facts=sample(core.Map,core.Role,core.Fact)
        world=world.revise(retract=("a-r-c",))
        law=core.Law("law",("r","s"),"h",("r","b"),
                     fit_versions=(("ctx",world.scope_versions["ctx"]),))
        p=plan(world,(PathSpec.from_hkb(law),))
        budget=ExtractionBudget(max_work_units=10000)
        before=world.dump()
        result=extract_path_view(world,p,budget,owner="owner")
        self.assertTrue(result.complete)
        self.assertEqual(set(e.id for e in result.view.edges),{"a-r-b","b-s-d"})
        trace=core.inspect(world,law,"ctx","a")
        self.assertEqual(len(trace),1)
        self.assertEqual(trace[0].expected,"d")
        self.assertEqual(trace[0].dependencies,{e.id for e in result.view.edges})
        self.assertTrue(verify_current_view(world,result.view,budget,owner="owner").ok)
        self.assertEqual(world.dump(),before)
        revised=world.revise(retract=("b-s-d",))
        with self.assertRaises(StaleSnapshot):
            extract_path_view(revised,p,budget,owner="owner")
        stale=extract_path_view(revised,plan(revised,(PathSpec.from_hkb(law),)),
                                budget,owner="owner")
        self.assertFalse(stale.complete)
        self.assertEqual(stale.stale_paths,("law",))


if __name__=="__main__":
    unittest.main()
