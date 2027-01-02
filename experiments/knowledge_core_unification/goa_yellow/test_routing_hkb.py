"""Actual-HKB routing qualification checks; skip without pinned external core."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

try:
    from .benchmark_routing_hkb import (
        load_actual, make_case, observation, offers, execution, semantics,
        quality, evaluate, run, LEARNED, Mode, STATIC, RANDOM,
    )
except ImportError:
    from benchmark_routing_hkb import (
        load_actual, make_case, observation, offers, execution, semantics,
        quality, evaluate, run, LEARNED, Mode, STATIC, RANDOM,
    )


CORE = os.environ.get("GOA_HKB_CORE_PATH", "")


@unittest.skipUnless(CORE and Path(CORE).is_file(), "pinned upstream HKB U15 core not supplied")
class ActualHKBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = load_actual(CORE)

    def test_direct_mode_only_even_with_large_scope_noise(self):
        c = replace(make_case(self.h, 64001, 0, "direct_flood"), budget=1024)
        ob = observation(c, None, 0)
        self.assertEqual(tuple(o.mode for o in offers(c, ob)), (Mode.FAST,))
        original = c.world.version
        stage, receipt = execution(c, ob, offers(c, ob)[0])
        self.assertLessEqual(receipt.charged, receipt.limit)
        self.assertEqual(quality(c, stage), 1.)
        self.assertEqual(c.world.version, original)

    def test_declared_law_audit_does_not_promote_direct_prefix(self):
        c = replace(make_case(self.h, 64003, 0, "head_collision"), budget=1024)
        ob = observation(c, None, 0)
        menu = offers(c, ob)
        fast, _ = execution(c, ob, next(o for o in menu if o.mode == Mode.FAST))
        self.assertNotEqual(semantics(c, fast)[0], "fact")
        deep, receipt = execution(c, ob, next(o for o in menu if o.mode == Mode.DEEP))
        self.assertEqual(quality(c, deep), 1.)
        self.assertEqual(semantics(c, deep)[0], "refused")

    def test_novel_rule_cases_use_upstream_truth(self):
        for family in ("guard_true", "guard_false", "guard_conflict", "nonfunctional_branch",
                       "functional_path_conflict", "competing_laws", "scope_noise", "dependent_head"):
            c = replace(make_case(self.h, 64007, 0, family), budget=1024)
            before = c.world.version
            ob = observation(c, None, 0)
            stage, receipt = execution(c, ob, next(o for o in offers(c, ob) if o.mode == Mode.DEEP))
            self.assertLessEqual(receipt.charged, 1024)
            status, vals, final = semantics(c, stage)
            if final:
                self.assertEqual((status, vals), c.expected)
            self.assertEqual(c.world.version, before)

    def test_full_cohort_scope_safety_and_gate_contract(self):
        r = run(self.h)
        self.assertEqual(r["protocol"]["fit_queries"], 96)
        self.assertEqual(r["protocol"]["held_queries"], 108)
        self.assertEqual(set(r["gate"]), set(LEARNED))
        for report in r["held_diagnostic"].values():
            self.assertEqual(report["unsafe"], 0)
            self.assertEqual(report["cap_violations"], 0)
            self.assertEqual(report["direct_only_queries"], 12)
            self.assertEqual(report["direct_expensive_calls"], 0)
        if not any(a["admitted"] for a in r["gate"].values()):
            self.assertIn(r["selected_policy"], STATIC)


if __name__ == "__main__":
    unittest.main()
