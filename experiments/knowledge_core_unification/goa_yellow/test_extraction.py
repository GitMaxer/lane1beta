"""Extraction unit and pinned HKB Ultimate interoperability tests."""
from dataclasses import dataclass, replace
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import random
import sys
import unittest

from .extraction import (EdgeRef, ExtractionBudget, GraphRequest, NavigationBatch,
                         NavigationSeed, StaleSnapshot, extract_view, extend_view, verify_current_view)


@dataclass(frozen=True)
class Role:
    name: str
    domain: str
    target: str
    functional: bool = True


@dataclass(frozen=True)
class Fact:
    key: str
    scope: str
    subject: str
    role: str
    obj: str
    source: str
    origin: str = "observation"


class LookupOnly(dict):
    # Accidental whole-world scans fail immediately.
    def __iter__(self):
        raise AssertionError("extraction must not iterate global index")

    def items(self):
        raise AssertionError("extraction must not enumerate global index")

    def values(self):
        raise AssertionError("extraction must not enumerate global index")

    def keys(self):
        raise AssertionError("extraction must not enumerate global index")


class FixtureMap:
    def __init__(self, entities, roles, facts):
        self.version = "fixture-v1"
        self.scope_versions = LookupOnly({"ctx": "scope-v1", "other": "scope-other"})
        self.entities = LookupOnly(entities)
        self.schema = LookupOnly({r.name: r for r in roles})
        self.records = LookupOnly({f.key: f for f in facts})
        index = {}
        for f in facts:
            index.setdefault((f.scope, f.subject, f.role), []).append(f)
        self.index = LookupOnly({k: tuple(sorted(v, key=lambda f: f.key))
                                 for k, v in index.items()})
        self.calls = []

    @property
    def facts(self):
        raise AssertionError("extraction must not scan all facts")

    def lookup(self, scope, subject, role):
        self.calls.append((scope, subject, role))
        return self.index.get((scope, subject, role), ())


def sample(Map=FixtureMap, RoleClass=Role, FactClass=Fact):
    entities = {"a": "X", "b": "Y", "c": "Y", "d": "Z", "e": "Z"}
    roles = (RoleClass("r", "X", "Y"), RoleClass("s", "Y", "Z"),
             RoleClass("u", "X", "Y", False), RoleClass("h", "X", "Z"))
    facts = (FactClass("a-r-b", "ctx", "a", "r", "b", "src1"),
             FactClass("a-r-c", "ctx", "a", "r", "c", "src2"),
             FactClass("b-s-d", "ctx", "b", "s", "d", "src3"),
             FactClass("a-u-b", "ctx", "a", "u", "b", "src1"),
             FactClass("a-u-c", "ctx", "a", "u", "c", "src2"),
             FactClass("a-u-c-2", "ctx", "a", "u", "c", "src2"),
             FactClass("other", "other", "a", "r", "c", "other-source"),
             FactClass("other2", "other", "c", "s", "e", "other-source"))
    return Map(entities, roles, facts), facts


def direct(world, **kwargs):
    config = dict(owner="owner", generation=world.version, context="ctx",
                  roles=("r", "s", "u", "h"), depth=2, subjects=("a",),
                  expected_scope_version=world.scope_versions.get("ctx", ""))
    config.update(kwargs)
    return GraphRequest(**config)


def slots(view):
    return {(x.subject, x.predicate): x for x in view.slots}


def vector(i=0, sign=1):
    return tuple(sign if x == i else 0 for x in range(64))


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.world, self.facts = sample()
        self.budget = ExtractionBudget()

    def pull(self, request=None, budget=None, navigation=None):
        return extract_view(self.world, request or direct(self.world), budget or self.budget,
                            owner="owner", navigation=navigation)

    def verify(self, view, budget=None):
        return verify_current_view(self.world, view, budget or self.budget, owner="owner")

    def test_exact_typed_read_with_conflict_and_open_world(self):
        view = self.pull()
        self.assertTrue(view.complete)
        self.assertEqual(view.cost.candidate_reads, 0)
        self.assertEqual(view.cost.rows_inspected, 6)
        self.assertEqual(view.cost.accepted_nodes, 4)
        self.assertEqual(view.cost.lookups, len(self.world.calls))
        self.assertEqual(view.cost.lookups, 5)
        by_slot = slots(view)
        self.assertEqual(by_slot["a", "r"].status, "conflict")
        self.assertEqual(by_slot["a", "r"].edge_ids, ("a-r-b", "a-r-c"))
        self.assertEqual(by_slot["a", "u"].status, "observed")
        self.assertEqual(by_slot["a", "u"].edge_ids, ("a-u-b", "a-u-c", "a-u-c-2"))
        self.assertEqual(by_slot["a", "h"].status, "missing")
        self.assertEqual(by_slot["c", "s"].status, "missing")
        self.assertNotIn(("a", "s"), by_slot)  # invalid typed domain, not absence
        self.assertTrue(all(e.context == "ctx" and e.polarity == 1 and
                            e.status == "observation" and e.version == self.world.version
                            for e in view.edges))
        self.assertTrue(self.verify(view).ok)

    def test_budget_must_not_hide_conflicting_alternative(self):
        budget = replace(self.budget, max_rows=1, max_edges=1)
        view = self.pull(direct(self.world, roles=("r",), depth=1), budget)
        self.assertFalse(view.complete)
        self.assertEqual(view.edges, ())
        self.assertEqual(slots(view)["a", "r"].status, "truncated")
        self.assertEqual(view.cost.rows_inspected, 0)
        self.assertEqual(view.cost.rows_skipped_before_inspection, 2)
        self.assertTrue(self.verify(view, budget).ok)
        # Exact boundary preserves both and conflict, never first match.
        view = self.pull(direct(self.world, roles=("r",), depth=1),
                         replace(budget, max_rows=2, max_edges=2))
        self.assertTrue(view.complete)
        self.assertEqual(slots(view)["a", "r"].status, "conflict")

    def test_no_inspection_of_oversized_slot(self):
        class Trap:
            def __getattribute__(self, name):
                raise AssertionError("oversized slot row inspected")
        self.world.index["ctx", "a", "r"] = (Trap(),) * 100000
        view = self.pull(direct(self.world, roles=("r",), depth=1),
                         replace(self.budget, max_rows=1))
        self.assertEqual(view.cost.rows_inspected, 0)
        self.assertEqual(view.cost.rows_skipped_before_inspection, 100000)
        self.assertEqual(view.edges, ())

    def test_node_budget_atomic(self):
        view = self.pull(direct(self.world, roles=("r",), depth=1),
                         replace(self.budget, max_nodes=2))
        self.assertEqual(view.cost.rows_inspected, 2)
        self.assertEqual(view.cost.accepted_nodes, 1)
        self.assertEqual(view.edges, ())
        self.assertEqual(slots(view)["a", "r"].status, "truncated")

    def test_exact_bounded_depth(self):
        view = self.pull(direct(self.world, depth=1))
        self.assertTrue(view.complete)
        self.assertNotIn(("b", "s"), slots(view))
        self.assertNotIn("b-s-d", [e.id for e in view.edges])
        self.assertTrue(self.verify(view).ok)

    def test_caps_and_absent_slots(self):
        # Exhaust role checks before reaching h; absent is not missing.
        view = self.pull(budget=replace(self.budget, max_role_checks=1))
        self.assertFalse(view.complete)
        self.assertEqual(view.cost.lookups, 1)
        self.assertNotIn(("a", "h"), slots(view))
        self.assertTrue(self.verify(view, replace(self.budget, max_role_checks=1)).ok)
        view = self.pull(budget=replace(self.budget, max_lookups=0))
        self.assertFalse(view.complete)
        self.assertEqual(view.cost.lookups, 0)
        self.assertEqual(slots(view)["a", "r"].status, "truncated")

    def test_navigation_zone_context_pin_and_selection(self):
        q = direct(self.world, subjects=(), cue=vector(), active_zones=(0,), min_score=.5)
        b = NavigationBatch("owner", self.world.version, "ctx", (
            NavigationSeed("b", 1, vector()),  # correct direction but inactive zone
            NavigationSeed("c", 0, vector(1)),  # low similarity
            NavigationSeed("a", 0, vector()),
        ))
        view = self.pull(q, navigation=b)
        self.assertTrue(view.complete)
        self.assertEqual(view.cost.candidate_reads, 3)
        self.assertEqual(tuple(h.subject for h in view.seeds), ("a",))
        self.assertEqual(view.seeds[0].zone, 0)
        self.assertEqual(view.seeds[0].score, 1.)
        self.assertNotIn("other", [e.id for e in view.edges])
        with self.assertRaises(StaleSnapshot):
            self.pull(q, navigation=replace(b, context="other"))
        with self.assertRaises(StaleSnapshot):
            self.pull(q, navigation=replace(b, generation="previous"))
        with self.assertRaises(StaleSnapshot):
            self.pull(q, navigation=replace(b, owner="wrong"))
        view = self.pull(q, replace(self.budget, max_candidates=2), b)
        self.assertFalse(view.complete)
        self.assertIn("candidate_budget", view.reason)
        self.assertEqual(view.cost.candidate_reads, 2)
        self.assertEqual(view.edges, ())

    def test_navigation_ties_truncated_and_deterministic(self):
        q = direct(self.world, subjects=(), cue=vector(), roles=("s",), depth=1)
        candidates = (NavigationSeed("c", 0, vector()), NavigationSeed("b", 0, vector()),
                      NavigationSeed("b", 1, vector()))
        b = NavigationBatch("owner", self.world.version, "ctx", candidates)
        budget = replace(self.budget, max_seeds=1)
        a = self.pull(q, budget, b)
        r = self.pull(q, budget, replace(b, candidates=tuple(reversed(candidates))))
        self.assertEqual(a.view_digest, r.view_digest)
        self.assertFalse(a.complete)
        self.assertIn("seed_budget", a.reason)
        self.assertEqual(a.seeds[0].subject, "b")
        self.assertEqual(a.seeds[0].zone, 0)

    def test_invalid_navigation_vector_refuses_not_poisoned(self):
        q = direct(self.world, subjects=(), cue=vector())
        b = NavigationBatch("owner", self.world.version, "ctx", (
            NavigationSeed("a", 0, (float("nan"),)*64), NavigationSeed("a", 0, vector())))
        view = self.pull(q, navigation=b)
        self.assertFalse(view.complete)
        self.assertIn("malformed_candidate", view.reason)
        self.assertEqual(view.seeds[0].score, 1.)
        with self.assertRaises(ValueError):
            direct(self.world, subjects=(), cue=(0,)*64)
        with self.assertRaises(ValueError):
            direct(self.world, subjects=(), cue=(1,)*63)

    def test_current_provenance_forgery_and_stale_refused(self):
        v = self.pull()
        e = v.edges[0]
        self.assertFalse(self.verify(replace(v, edges=(replace(e, source="fake"),)+v.edges[1:])).ok)
        self.assertFalse(self.verify(replace(v, edges=(replace(e, polarity=-1),)+v.edges[1:])).ok)
        self.assertFalse(self.verify(replace(v, edges=(replace(e, polarity=True),)+v.edges[1:])).ok)
        self.assertFalse(self.verify(replace(v, edges=(replace(e, scope_version="other"),)+v.edges[1:])).ok)
        r = slots(v)["a", "r"]
        one = replace(r, status="observed", edge_ids=(r.edge_ids[0],))
        forged = replace(v, edges=tuple(e for e in v.edges if e.id != r.edge_ids[1]),
                         slots=tuple(one if s == r else s for s in v.slots))
        self.assertFalse(self.verify(forged).ok)
        missing = slots(v)["a", "h"]
        self.assertFalse(self.verify(replace(v, slots=tuple(s for s in v.slots if s != missing))).ok)
        self.assertFalse(self.verify(replace(v, owner="foreign")).ok)
        self.world.version = "fixture-v2"
        self.assertFalse(self.verify(v).ok)
        with self.assertRaises(StaleSnapshot):
            self.pull(direct(self.world, generation="fixture-v1"))

    def test_malformed_adapter_lookup_rejected(self):
        q = direct(self.world, roles=("r",), depth=1)
        self.world.index["ctx", "a", "r"] = (self.facts[-2],)  # another context
        with self.assertRaises(ValueError):
            self.pull(q)
        self.world.index["ctx", "a", "r"] = (replace(self.facts[0], source="fake"),)
        with self.assertRaises(ValueError):
            self.pull(q)

    def test_empty_scope_is_unknown_not_negative(self):
        view = self.pull(direct(self.world, context="unknown", expected_scope_version="",
                                roles=("r",), depth=1))
        self.assertTrue(view.complete)
        self.assertEqual(view.scope_version, "")
        self.assertEqual(slots(view)["a", "r"].status, "missing")
        self.assertEqual(view.edges, ())
        self.assertTrue(self.verify(view).ok)

    def test_dynamic_adapter_changes_generation_mid_read(self):
        original = self.world.lookup
        def changed(*args):
            result = original(*args)
            self.world.version = "fixture-v2"
            return result
        request = direct(self.world)
        self.world.lookup = changed
        with self.assertRaises(StaleSnapshot):
            self.pull(request)

    def test_work_independent_of_unrelated_rows(self):
        original = self.pull()
        # Extra external evidence never read for this query.
        for i in range(20000):
            self.world.index["other", str(i), "r"] = (self.facts[-2],)
        later = self.pull()
        self.assertEqual(original.view_digest, later.view_digest)
        self.assertEqual(original.cost.lookups, 5)
        self.assertEqual(later.cost.candidate_reads, 0)

    def test_dispatch_exact_parity_and_matched_budget(self):
        # Same real index lookups and row costs, fewer failed role-domain checks.
        full = self.pull()
        static = self.pull(direct(self.world, domain_dispatch=False))
        self.assertEqual(full.edges, static.edges)
        self.assertEqual(full.slots, static.slots)
        self.assertEqual(full.cost.lookups, static.cost.lookups)
        self.assertEqual(full.cost.rows_inspected, static.cost.rows_inspected)
        self.assertEqual(full.cost.schema_reads, static.cost.schema_reads)
        self.assertEqual(full.cost.role_checks, 5)
        self.assertEqual(static.cost.role_checks, 12)
        budget = replace(self.budget, max_role_checks=5)
        fast = self.pull(budget=budget)
        slow = self.pull(direct(self.world, domain_dispatch=False), budget)
        self.assertTrue(fast.complete)
        self.assertFalse(slow.complete)
        self.assertGreater(len(fast.slots), len(slow.slots))
        self.assertTrue(self.verify(fast, budget).ok)
        self.assertTrue(self.verify(slow, budget).ok)

    def test_verifier_actual_role_checks_inclusive_caps(self):
        full = self.pull()
        ok = self.verify(full)
        self.assertTrue(ok.ok)
        self.assertEqual(ok.role_checks, full.cost.role_checks)
        self.assertEqual(ok.schema_reads, len(full.roles) + len(full.slots))
        self.assertEqual(ok.lookups, full.cost.lookups)
        # Verification independently fails closed at exact cap.
        cap = replace(self.budget, max_role_checks=full.cost.role_checks-1)
        refused = self.verify(full, cap)
        self.assertFalse(refused.ok)
        self.assertEqual(refused.reason, "role_check_budget")
        self.assertEqual(refused.role_checks, cap.max_role_checks)
        # Early stale/provenance refusal charges only work actually done.
        stale = self.verify(replace(full, generation="previous"))
        self.assertEqual((stale.lookups, stale.rows_inspected, stale.role_checks,
                          stale.schema_reads), (0,0,0,0))

    def test_targeted_extension_exact_monotonic_and_measured(self):
        before = self.pull(direct(self.world, depth=1))
        self.assertTrue(before.complete)
        self.assertNotIn(("b", "s"), slots(before))
        cap = replace(self.budget, max_role_checks=2, max_lookups=2, max_rows=1,
                      max_edges=1, max_nodes=1)
        calls_before = len(self.world.calls)
        ext = extend_view(self.world, before, (("b", "s"), ("c", "s")), cap,
                          owner="owner", verification_budget=self.budget)
        self.assertEqual(ext.status, "extended")
        self.assertEqual(ext.cost.lookups, 2)
        self.assertEqual(ext.cost.rows_inspected, 1)
        self.assertEqual(ext.cost.accepted_edges, 1)
        self.assertEqual(ext.cost.accepted_nodes, 1)
        self.assertEqual(ext.verification.lookups, before.cost.lookups)
        self.assertEqual(len(self.world.calls)-calls_before,
                         ext.verification.lookups+ext.cost.lookups)
        self.assertFalse(ext.view.complete)
        self.assertEqual(ext.view.depth, 2)
        self.assertEqual(slots(ext.view)["b", "s"].edge_ids, ("b-s-d",))
        self.assertEqual(slots(ext.view)["c", "s"].status, "missing")
        for key, slot in slots(before).items():
            self.assertEqual(slots(ext.view)[key], slot)
        self.assertTrue(self.verify(ext.view).ok)

    def test_targeted_extension_refuses_absent_authority_or_newly_reached(self):
        before = self.pull(direct(self.world, depth=1))
        ext = extend_view(self.world, before, (("e", "s"), ("a", "unknown")),
                          self.budget, owner="owner")
        self.assertEqual(ext.status, "partial")
        self.assertEqual(ext.cost.lookups, 0)
        self.assertIs(ext.view, before)
        # New slots may use only base-reachable subjects, not hidden target data.
        ext = extend_view(self.world, before, (("b", "s"), ("d", "s")),
                          self.budget, owner="owner")
        self.assertEqual(ext.status, "partial")
        self.assertEqual(ext.cost.lookups, 1)
        self.assertNotIn(("d", "s"), slots(ext.view))
        self.assertTrue(self.verify(ext.view).ok)
        stale = extend_view(self.world, replace(before, generation="bad"), (("b", "s"),),
                            self.budget, owner="owner")
        self.assertEqual(stale.status, "refused")
        self.assertEqual(stale.cost.lookups, 0)
        self.assertEqual(stale.verification.lookups, 0)

    def test_targeted_extension_preserves_atomic_conflict_and_total_caps(self):
        before = self.pull(direct(self.world, roles=("r",), depth=1),
                           replace(self.budget, max_rows=1))
        self.assertEqual(slots(before)["a", "r"].status, "truncated")
        small = replace(self.budget, max_rows=1)
        ext = extend_view(self.world, before, (("a", "r"),), small, owner="owner",
                          verification_budget=self.budget)
        self.assertEqual(ext.status, "partial")
        self.assertEqual(ext.cost.rows_inspected, 0)
        self.assertEqual(ext.view.edges, ())
        exact = extend_view(self.world, before, (("a", "r"),), self.budget, owner="owner")
        self.assertEqual(exact.status, "extended")
        self.assertEqual(slots(exact.view)["a", "r"].status, "conflict")
        self.assertEqual(slots(exact.view)["a", "r"].edge_ids, ("a-r-b", "a-r-c"))
        self.assertTrue(self.verify(exact.view).ok)
        tiny_total = replace(self.budget, max_edges=1)
        refused = extend_view(self.world, before, (("a", "r"),), self.budget,
                              owner="owner", verification_budget=tiny_total)
        self.assertEqual(refused.status, "partial")
        self.assertEqual(refused.view.edges, ())

    def test_pooled_zero_and_atomic_lookup_rows(self):
        class NoSchema(dict):
            def get(self, *args):
                raise AssertionError("zero work must not read schema")
        world, _ = sample()
        q = direct(world, roles=("r",), depth=1)
        world.schema = NoSchema()
        zero = extract_view(world, q, replace(self.budget, max_work_units=0), owner="owner")
        self.assertEqual(zero.cost.work_units, 0)
        self.assertFalse(zero.complete)
        self.assertEqual(world.calls, [])
        self.assertEqual(zero.reason, "work_budget")

        # Setup 2 (schema read + dispatch entry), seed 1, role 1,
        # lookup 1: five units. Two conflicting rows cannot fit in sixth.
        class Trap:
            def __getattribute__(self, name):
                raise AssertionError("partial row group inspected")
        self.world.index["ctx", "a", "r"] = (Trap(), Trap())
        q = direct(self.world, roles=("r",), depth=1)
        v = self.pull(q, replace(self.budget, max_work_units=6))
        self.assertEqual(v.cost.work_units, 5)
        self.assertEqual(v.cost.rows_inspected, 0)
        self.assertEqual(v.cost.rows_skipped_before_inspection, 2)
        self.assertEqual(slots(v)["a", "r"].status, "truncated")
        self.assertEqual(v.edges, ())

    def test_pooled_verification_and_early_slot_cardinality(self):
        v = self.pull()
        zero = self.verify(v, replace(self.budget, max_work_units=0))
        self.assertFalse(zero.ok)
        self.assertEqual(zero.work_units, 0)
        full = self.verify(v)
        self.assertTrue(full.ok)
        exact = self.verify(v, replace(self.budget, max_work_units=full.work_units))
        self.assertTrue(exact.ok)
        short = self.verify(v, replace(self.budget, max_work_units=full.work_units-1))
        self.assertFalse(short.ok)
        self.assertEqual(short.reason, "work_budget")
        self.assertLessEqual(short.work_units, full.work_units-1)
        class Trap:
            def __getattribute__(self, name):
                raise AssertionError("cardinality mismatch inspected")
        self.world.index["ctx", "a", "r"] = (Trap(),)*100000
        wrong = self.verify(v)
        self.assertFalse(wrong.ok)
        self.assertEqual(wrong.reason, "slot_cardinality_mismatch")
        self.assertEqual(wrong.rows_inspected, 0)

    def test_noncanonical_owner_rows_refused_without_sorting(self):
        q = direct(self.world, roles=("r",), depth=1)
        original = self.world.index["ctx", "a", "r"]
        v = self.pull(q)
        self.world.index["ctx", "a", "r"] = tuple(reversed(original))
        self.assertFalse(self.verify(v).ok)
        with self.assertRaises(ValueError):
            self.pull(q)

    def test_pooled_navigation_streaming_topk_oracle(self):
        # Independent rank oracle over a detached candidate list. Only selected
        # top-k are retained by extraction; its score cost is explicitly metered.
        for seed in range(40):
            rng = random.Random(seed+1000)
            entities = {str(i): "N" for i in range(20)}
            roles = (Role("r", "N", "N"),)
            world = FixtureMap(entities, roles, ())
            candidates = tuple(NavigationSeed(str(rng.randrange(20)), rng.randrange(3),
                                               vector(rng.randrange(2), rng.choice((-1,1))))
                               for _ in range(80))
            b = NavigationBatch("owner", world.version, "ctx", candidates)
            q = direct(world, roles=("r",), subjects=(), cue=vector(),
                       active_zones=(0, 1), depth=1)
            budget = replace(self.budget, max_seeds=4, max_candidates=80)
            v = extract_view(world, q, budget, owner="owner", navigation=b)
            expected = {}
            for c in candidates:
                if c.zone in q.active_zones:
                    key = (-float(c.vector[0]), c.subject, c.zone)
                    if c.subject not in expected or key < expected[c.subject]:
                        expected[c.subject] = key
            ranked = sorted(expected.values())[:4]
            actual = [(-h.score, h.subject, h.zone) for h in v.seeds]
            self.assertEqual(actual, ranked)
            self.assertLessEqual(v.cost.ranking_checks, 4*v.cost.candidate_reads)
            self.assertLessEqual(v.cost.vector_coordinates, 64*(v.cost.candidate_reads+1))
            self.assertTrue(verify_current_view(world, v, budget, owner="owner").ok)
            work = rng.randrange(400)
            limited = extract_view(world, q, replace(budget, max_work_units=work),
                                   owner="owner", navigation=b)
            self.assertLessEqual(limited.cost.work_units, work)
            self.assertFalse(limited.complete)

    def test_pooled_budget_random_and_extension(self):
        q = direct(self.world)
        full = self.pull()
        for work in range(full.cost.work_units+2):
            cap = replace(self.budget, max_work_units=work)
            v = self.pull(q, cap)
            self.assertLessEqual(v.cost.work_units, work)
            self.assertTrue(self.verify(v).ok)
            self.assertLessEqual(self.verify(v, cap).work_units, work)
        before = self.pull(direct(self.world, depth=1))
        for work in range(15):
            cap = replace(self.budget, max_work_units=work)
            ext = extend_view(self.world, before, (("b", "s"), ("c", "s")), cap,
                              owner="owner", verification_budget=self.budget)
            self.assertLessEqual(ext.cost.work_units, work)
            self.assertTrue(self.verify(ext.view).ok)

    def test_combined_extension_work_cap_no_reserve_underuse(self):
        before = self.pull(direct(self.world, depth=1))
        full = extend_view(self.world, before, (("b", "s"), ("c", "s")),
                           self.budget, owner="owner")
        self.assertEqual(full.status, "extended")
        exact = extend_view(self.world, before, (("b", "s"), ("c", "s")),
                            self.budget, owner="owner",
                            max_total_work_units=full.work_units)
        self.assertEqual(exact.status, "extended")
        self.assertEqual(exact.work_units, full.work_units)
        self.assertEqual(exact.view.edges, full.view.edges)
        for cap in range(full.work_units):
            v = extend_view(self.world, before, (("b", "s"), ("c", "s")),
                            self.budget, owner="owner", max_total_work_units=cap)
            self.assertLessEqual(v.work_units, cap)
            self.assertNotEqual(v.status, "extended")

    def test_randomized_budget_soundness_against_independent_scan(self):
        for seed in range(40):
            rng = random.Random(seed)
            entities = {str(i): "N" for i in range(15)}
            roles = (Role("r", "N", "N"), Role("s", "N", "N", False))
            fs = tuple(Fact(str(i), rng.choice(("ctx", "ctx", "other")),
                            str(rng.randrange(15)), rng.choice(("r", "s")),
                            str(rng.randrange(15)), str(rng.randrange(3)))
                       for i in range(100))
            world = FixtureMap(entities, roles, fs)
            q = direct(world, roles=("r", "s"), subjects=("0", "1"), depth=3)
            for constrained in (False, True):
                budget = (ExtractionBudget(max_rows=rng.randrange(30),
                                           max_edges=rng.randrange(30),
                                           max_nodes=rng.randrange(2, 15),
                                           max_lookups=rng.randrange(15),
                                           max_role_checks=rng.randrange(15))
                          if constrained else ExtractionBudget())
                v = extract_view(world, q, budget, owner="owner")
                self.assertLessEqual(v.cost.rows_inspected, budget.max_rows)
                self.assertLessEqual(v.cost.lookups, budget.max_lookups)
                self.assertLessEqual(v.cost.role_checks, budget.max_role_checks)
                self.assertLessEqual(len(v.edges), budget.max_edges)
                self.assertTrue(verify_current_view(world, v, budget, owner="owner").ok,
                                (seed, constrained, v.reason))
                assumed = {e.id: e for e in v.edges}
                for slot in v.slots:
                    rows = [f for f in fs if (f.scope, f.subject, f.role) ==
                            ("ctx", slot.subject, slot.predicate)]
                    if slot.status == "truncated":
                        self.assertFalse(slot.edge_ids)
                        continue
                    self.assertEqual(set(slot.edge_ids), {f.key for f in rows})
                    expected = ("missing" if not rows else "conflict" if slot.functional
                                and len({f.obj for f in rows}) > 1 else "observed")
                    self.assertEqual(slot.status, expected)
                    self.assertEqual({assumed[f.key].source for f in rows},
                                     {f.source for f in rows})
                if v.complete:
                    frontier = set(q.subjects)
                    expected_slots = set()
                    for _ in range(q.depth):
                        expected_slots.update((n, role.name) for n in frontier for role in roles)
                        frontier = {f.obj for f in fs if f.scope == "ctx" and
                                    f.subject in frontier}
                    self.assertEqual(set(slots(v)), expected_slots)


class PinnedHKBInteroperability(unittest.TestCase):
    # Explicit read-only path to the exact external HKB Ultimate release,
    # never downloaded at test import/runtime and never vendored into GOA.
    def test_actual_hkb_map_lookup_and_revision(self):
        path = os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        source = Path(path)
        self.assertEqual(sha256(source.read_bytes()).hexdigest(),
                         "68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998")
        spec = importlib.util.spec_from_file_location("_goa_pinned_hkb_core", source)
        core = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = core
        spec.loader.exec_module(core)
        world, facts = sample(core.Map, core.Role, core.Fact)
        before = world.dump()
        request = direct(world)
        budget = ExtractionBudget()
        view = extract_view(world, request, budget, owner="owner")
        self.assertTrue(view.complete)
        self.assertEqual(slots(view)["a", "r"].status, "conflict")
        self.assertTrue(verify_current_view(world, view, budget, owner="owner").ok)
        self.assertEqual(before, world.dump())
        start = extract_view(world, direct(world, depth=1), budget, owner="owner")
        ext = extend_view(world, start, (("b", "s"), ("c", "s")), budget, owner="owner")
        self.assertEqual(ext.status, "extended")
        self.assertEqual(slots(ext.view)["b", "s"].edge_ids, ("b-s-d",))
        self.assertTrue(verify_current_view(world, ext.view, budget, owner="owner").ok)
        self.assertEqual(before, world.dump())
        revised = world.revise(retract=("a-r-c",))
        self.assertNotEqual(world.version, revised.version)
        self.assertFalse(verify_current_view(revised, view, budget, owner="owner").ok)
        with self.assertRaises(StaleSnapshot):
            extract_view(revised, request, budget, owner="owner")
        new = extract_view(revised, direct(revised), budget, owner="owner")
        self.assertEqual(slots(new)["a", "r"].status, "observed")
        self.assertEqual(slots(new)["a", "r"].edge_ids, ("a-r-b",))
        self.assertTrue(verify_current_view(revised, new, budget, owner="owner").ok)
        # A change in another scope still retires a globally pinned view.
        other = world.revise(retract=("other",))
        self.assertEqual(world.scope_versions["ctx"], other.scope_versions["ctx"])
        self.assertFalse(verify_current_view(other, view, budget, owner="owner").ok)


if __name__ == "__main__":
    unittest.main()
