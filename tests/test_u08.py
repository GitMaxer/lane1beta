"""Intervention identities, negative controls and held-out physical readout."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.u07.samples import cases
from experiments.u08.chamber import (CAUSAL, LAWS, NOMINAL, POWERS, ROLES, STRESS,
                                     Chamber, _settings)
from hkb import Joint, Panel, ground, plan_interventions
from hkb.registry import LawIndex, LawRecord


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Chamber(8100)
        cls.study = ground(cls.rig.train, ROLES)
        cls.plan = plan_interventions(cls.study, 3, seed=8100)
        cls.results = {kind: cls.plan.audit(cls.rig.reader(kind)) for kind in CAUSAL}

    def test_inference_does_not_observe_world_type(self):
        self.assertEqual(len(self.study.contenders), 3)
        self.assertEqual({a.unit for a in self.study.contenders}, {"K", "mol", "m3"})
        self.assertLess(np.ptp([a.score for a in self.study.contenders]), 1e-12)
        self.assertEqual(ground(self.rig.train, reversed(ROLES)), self.study)
        self.assertEqual(self.plan.selected, tuple(a.role for a in self.study.contenders))

    def test_bad_controls(self):
        for controls in ((), ("x0", "x0"), ("t0",), ("P0",), ("P1",), ("missing",)):
            with self.assertRaises(ValueError):
                ground(self.rig.train, controls)
        for budget in (-1, 7, True, 2.5):
            with self.assertRaises(ValueError):
                plan_interventions(self.study, budget, seed=3)
        with self.assertRaises(ValueError):
            plan_interventions(self.study, 3, seed=3, policy="cheat")

    def test_physical_readout_both_directions(self):
        for i, kind in enumerate(CAUSAL):
            d = self.results[kind]
            self.assertEqual(d.status, "conditional")
            self.assertEqual((d.anchor.role, d.anchor.power), (self.rig.names[i], POWERS[i]))
            self.assertEqual(d.anchor.unit, NOMINAL[i][1])
            self.assertEqual(d.revision.parent, LAWS[0].key)
            self.assertEqual(d.revision.operator.dimension, LAWS[0].operator.dimension)
            self.assertEqual(set(d.revision.sources), d.origin.groups)
            index = LawIndex([LawRecord.numerical(d.revision)])
            self.assertEqual(index.using(d.anchor.role)[0].key, d.revision.key)
            p, y, masked, x = self.rig.test(kind)
            self.assertNotIn(d.anchor.role, masked.observed_roles)
            self.assertTrue(p.blind and masked.target.blind)
            self.assertFalse(set(u for u, _ in p.columns) & {law.head for law in LAWS})
            self.assertLess(np.mean(abs(d.predict(p)-y)/p.base), .01)
            self.assertLess(np.mean(abs(d.estimate(masked)/x-1)), .01)
            with self.assertRaises(ValueError):
                d.predict(self.rig.train.target)
            with self.assertRaises(ValueError):
                d.estimate(self.rig.test(CAUSAL[(i+1)%3])[2])

    def test_falls_back_rowwise_outside_support(self):
        d = self.results["temperature"]
        data = _settings(self.rig.names, np.array([[1.24]*6, [1.25]*6, [1.15]*6]))
        data["t0"][1][2] = 290.
        data["P0"] = ("Pa", (), ())
        batch = cases((LAWS[0],), "outside", data, hide="P0")
        p = Panel(LAWS[0], batch)
        observed = d.predict(p)
        self.assertGreater(observed[0], p.base[0])
        np.testing.assert_array_equal(observed[1:], p.base[1:])
        masked = Panel(LAWS[0], cases((LAWS[0],), "missing", data, hide=("P0", d.anchor.role)))
        np.testing.assert_array_equal(d.predict(masked), masked.base)

    def test_counterexamples_preserve_the_original_law(self):
        panel = self.rig.test("temperature")[0]
        for kind, status in (("meter", "instrument"), ("pickup", "instrument"),
                             ("proxy", "correlation_only"), ("switch", "inconclusive"),
                             ("dual", "ambiguous"), ("noise", "inconclusive"),
                             ("sham", "inconclusive"), ("mixed", "mixed")):
            d = self.plan.audit(self.rig.reader(kind))
            self.assertEqual(d.status, status, kind)
            self.assertIsNone(d.revision)
            np.testing.assert_array_equal(d.predict(panel), panel.base)
            with self.assertRaises(ValueError):
                d.estimate(self.rig.test("temperature")[2])
            with self.assertRaises(ValueError):
                d.recheck(self.rig.reader("temperature"))

    def test_untested_rival_blocks_even_a_positive_pair(self):
        short = plan_interventions(self.study, 2, seed=8100)
        d = short.audit(self.rig.reader("temperature"))
        self.assertIn("response", {c.state for c in d.checks})
        self.assertEqual(d.status, "incomplete")
        self.assertIsNone(d.revision)

    def test_bound_and_ordered_randomized_pairs(self):
        first, second = [list(self.plan.requests(i)) for i in (0, 1)]
        self.assertEqual(len(first), 5)
        self.assertEqual(len({q.key for q in first+second}), 10)
        for a, b in zip(first[2:], second[2:]):
            self.assertEqual(sum(a.signs), 0)
            self.assertNotEqual(a.levels, b.levels)
            self.assertEqual(a.role, b.role)
        answer = self.rig.reader("temperature")
        with self.assertRaises(ValueError):
            self.plan.audit(lambda r: answer(r)[::-1])
        with self.assertRaises(ValueError):
            self.plan.audit(lambda r: (answer(r)[0],)*2)
        with self.assertRaises(ValueError):
            self.plan.audit(lambda r: answer(first[0]))

    def test_invalid_assignments_and_dependencies(self):
        answer = self.rig.reader("temperature")
        role = self.rig.names[0]
        # An alternative source with the correct identities but wrong contents.
        def rigged(r, fault):
            primary, ref = answer(r)
            if r.role != role or r.witness != 0:
                return primary, ref
            data = {k: (u, np.array(v), np.zeros(len(v)))
                    for (k, u), v in primary.target.columns.items()}
            for panel in (primary.target, *primary.aux):
                data[panel.law.head] = ("Pa", np.array(panel.ratio)*panel.base, panel.scale)
            lineage = {}
            if fault == "dose":
                data[role][1][0] *= .99
            if fault == "other":
                data[self.rig.names[1]][1][0] *= 1.1
            if fault == "uncertain":
                data[role][2][0] = 1.
            if fault == "reuse":
                lineage["P0"] = ("open8100/P2",)
            if fault == "linked":
                lineage[role] = lineage["P2"] = ("common",)
            if fault == "heads":
                lineage["P0"] = lineage["P1"] = ("common",)
            if fault == "target_only":
                for law in LAWS[1:]:
                    data[law.head][1][:] = primary.target.base
            replacement = Joint(LAWS, cases(LAWS, f"{r.key}.work", data, lineage=lineage))
            return replacement, ref

        for fault in ("dose", "other", "uncertain", "reuse"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.plan.audit(lambda r: rigged(r, fault))
        for fault in ("linked", "heads", "target_only"):
            d = self.plan.audit(lambda r: rigged(r, fault))
            self.assertEqual(d.status, "inconclusive" if fault == "target_only" else "dependent")
            self.assertIsNone(d.revision)

    def test_no_promotion_from_an_uninformative_dose(self):
        narrow = replace(self.study, anchors=tuple(
            replace(a, bounds=(a.scale*.999, a.scale*1.001)) for a in self.study.anchors))
        d = plan_interventions(narrow, 3, seed=8100).audit(self.rig.reader("temperature"))
        self.assertIn("underpowered", {c.state for c in d.checks})
        self.assertEqual(d.status, "inconclusive")

    def test_common_mode_is_indistinguishable_until_chain_is_isolated(self):
        physical = self.results["temperature"]
        false = self.plan.audit(self.rig.reader(STRESS))
        self.assertEqual(physical.key, false.key)
        confirmed = physical.recheck(self.rig.reader("temperature"))
        withdrawn = false.recheck(self.rig.reader(STRESS))
        self.assertEqual(confirmed.status, "conditional")
        self.assertEqual(withdrawn.status, "revoked")
        self.assertIsNone(withdrawn.revision)
        self.assertEqual(withdrawn.previous, false.key)
        self.assertEqual(withdrawn.checks[:10], false.checks)
        self.assertNotEqual(confirmed.key, withdrawn.key)
        self.assertEqual(false.status, "conditional")
        self.assertLess(false.origin.groups, withdrawn.origin.groups)
        with self.assertRaises(ValueError):
            confirmed.recheck(self.rig.reader("temperature"))
        panel = self.rig.test("temperature")[0]
        np.testing.assert_array_equal(withdrawn.predict(panel), panel.base)

    def test_isolation_is_required_for_the_deployment_reader(self):
        from hkb import PhysicalMemory
        panel = self.rig.test("temperature")[0]
        read = self.rig.reader("temperature")
        initial = self.results["temperature"]
        self.assertIsNone(PhysicalMemory((initial,)).resolve(LAWS[0]))
        memory = PhysicalMemory().learn(self.plan, read, read)
        self.assertIs(memory.learn(self.plan, read, read), memory)
        active = memory.resolve(LAWS[0])
        self.assertEqual(active.previous, initial.key)
        self.assertEqual(memory.index.using(active.anchor.role)[0].key, active.revision.key)
        np.testing.assert_array_equal(memory.predict(panel), initial.predict(panel))
        source = "open8100/P1"
        self.assertEqual(memory.affected(source), (active,))
        disabled = memory.without(source)
        self.assertFalse(disabled.index.using(active.anchor.role))
        np.testing.assert_array_equal(disabled.predict(panel), panel.base)
        self.assertEqual(disabled.history, memory.history)
        self.assertIsNotNone(memory.resolve(LAWS[0]))
        with self.assertRaises(ValueError):
            disabled.without("other")
        with self.assertRaises(ValueError):
            memory.predict(self.rig.train.target)

    def test_dissent_and_retraction_are_not_last_writer_wins(self):
        from hkb import PhysicalMemory
        read = self.rig.reader("temperature")
        other = self.rig.reader("volume")
        m = PhysicalMemory().learn(self.plan, read, read)
        conflict = m.learn(self.plan, other, other)
        self.assertIsNone(conflict.resolve(LAWS[0]))
        self.assertIsNone(PhysicalMemory(conflict.history[::-1]).resolve(LAWS[0]))
        self.assertEqual(len(conflict.history), 2)
        revoked = m.learn(self.plan, read, self.rig.reader(STRESS))
        self.assertIsNone(revoked.resolve(LAWS[0]))
        self.assertEqual(revoked.history[-1].status, "revoked")
        self.assertFalse(revoked.index.using("P0"))

    def test_failed_controls_do_not_spend_a_third_witness(self):
        result = self.plan.confirm(self.rig.reader("proxy"), lambda r: self.fail())
        self.assertEqual(result.status, "correlation_only")
        self.assertEqual(len(result.checks), 10)

    def test_declared_error_shared_with_setting_blocks_discovery(self):
        from experiments.u08.chamber import _readings
        rng = np.random.default_rng(99)
        q = rng.uniform(.8, 1.2, (20, 6))
        data = _readings(_settings(self.rig.names, q), q[:, 0], rng)
        lineage = {"P1": ("reference",), self.rig.names[0]: ("reference",)}
        train = Joint(LAWS, cases(LAWS, "declared", data, lineage=lineage))
        self.assertFalse(train.linked)
        self.assertTrue(train.settings_linked)
        with self.assertRaises(ValueError):
            ground(train, ROLES)

    def test_random_permutation_is_independent_of_the_world_shuffle(self):
        random = plan_interventions(self.study, 3, seed=8100, policy="random")
        self.assertNotEqual(set(random.selected), set(self.rig.names[:3]))
        self.assertEqual(random, plan_interventions(self.study, 3, seed=8100, policy="random"))
        self.assertEqual(len(set(random.selected)), 3)
