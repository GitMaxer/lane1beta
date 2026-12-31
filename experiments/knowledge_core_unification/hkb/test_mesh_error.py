"""Invariant tests for HKB-09. The analytic panels are not evidence of native gain."""

import os
import unittest
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments.knowledge_core_unification.hkb import mesh_error as e
from experiments.knowledge_core_unification.hkb import mesh_error_benchmark as b
from experiments.knowledge_core_unification.hkb import mesh_error_capture as capture
from experiments.knowledge_core_unification.hkb.mesh_capture import corpus
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    ADO,
    HIGH,
    LOW,
    STOP,
    panel,
)


def build(rows):
    memory = e.MeshMemory("lab", 256, 3, 5, rms=True)
    pin = memory.revise(rows, expected=memory.generation)
    return memory, e.ErrorAttention(memory, "lab", 3, expected=pin)


class Estimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel()
        cls.memory, cls.reader = build(cls.rows)
        cls.pin = cls.memory.generation

    def test_out_of_group_supervision(self):
        fit, _ = e._paired(self.memory, "lab", 3, self.pin)
        groups = [
            w.group
            for w in self.memory.snapshot("lab", "sustain", 3, expected=self.pin)
            if w.partition == "fit"
        ]
        same_group = np.flatnonzero(np.asarray(groups) == groups[0])
        self.assertEqual(len(same_group), 2)
        before, first_loss = e._examples(fit, groups)
        # Replacing a sibling's prefix AND response must not affect the held query.
        altered = fit.copy()
        altered[same_group[1]] *= -2
        after, next_loss = e._examples(altered, groups)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(first_loss[0], next_loss[0])
        altered = fit.copy()
        altered[0, :, 2:] *= 2
        after, next_loss = e._examples(altered, groups)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertFalse(np.array_equal(first_loss[0], next_loss[0]))
        with self.assertRaises(ValueError):
            e._examples(fit, ["one"] * len(fit))

    def test_calibration_future_is_only_a_gate_for_decisions(self):
        def modify(w):
            z = w.array().copy()
            z[2:] *= -1.0
            return replace(w, values=z.tobytes())

        _, other = build(
            tuple(modify(w) if w.partition == "cal" else w for w in self.rows)
        )
        self.assertEqual(self.reader._reg, other._reg)
        self.assertEqual(self.reader._threshold, other._threshold)
        self.assertEqual(self.reader._model.routes, other._model.routes)
        self.assertNotEqual(self.reader._gates, other._gates)

    def test_each_half_is_blind_to_its_target(self):
        model = self.reader._model
        route = model.routes[0]
        sample = e._sample(self.rows[0].array()[:2], route)
        with patch.object(model.policy, "complete", wraps=model.policy.complete) as fit:
            features = model.features(sample)
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertEqual(fit.call_count, 2)
        for k, call in enumerate(fit.call_args_list):
            self.assertEqual(call.args[0], list(route[k::2]))
            self.assertEqual(call.args[1], sample.values[k::2])
        for r in model.routes:
            self.assertEqual(r[:8], route)
            self.assertEqual(len(set(r)), len(r))

    def test_positive_gain_and_surprise_are_both_required(self):
        s = np.ones(6)
        reg = e._Regressor((0.0,) * 6, (1.0,) * 6, (1.0, 2.0), ((0.0, 0.0),) * 6)
        self.assertEqual(e._decide(s, reg, 1.0).action, "stop")
        self.assertEqual(e._decide(s, reg, 0.99).action, "variance")
        self.assertEqual(
            e._decide(s, replace(reg, intercept=(3.0, 1.0)), 0.0).action, "global"
        )
        self.assertEqual(
            e._decide(s, replace(reg, intercept=(0.0, -1.0)), 0.0).action, "stop"
        )
        self.assertFalse(e.Gate(None, None, None).passed)

    def test_deterministic_pilot_under_unread_substitution(self):
        x = self.rows[0].array()[:2].copy()
        other = e._pack(x).copy()
        keep = list(self.reader._model.routes[0])
        other[~np.isin(np.arange(64), keep)] = -123.0
        changed = other.reshape(64, 2, 4).transpose(1, 0, 2).reshape(2, 256)

        def run(z, source):
            s = self.reader.capture("lab", 3, z, source, expected=self.pin)
            return s.advance(LOW, expected_pin=s.pin)

        self.assertFalse(np.array_equal(x, changed))
        u, v = run(x, "source-1"), run(changed, "source-1")
        self.assertNotEqual(u.pin, v.pin)
        self.assertEqual(u.decision, v.decision)
        self.assertEqual(u.measured, v.measured)
        self.assertEqual(
            [(f.status, f.frames) for f in u.forecasts],
            [(f.status, f.frames) for f in v.forecasts],
        )


class Session(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel()
        cls.memory, cls.reader = build(cls.rows)
        cls.gen = cls.memory.generation
        cls.probes = {}
        for w in cls.rows:
            z = w.array()[:2]
            signals = cls.reader._model.features(
                e._sample(z, cls.reader._model.routes[0])
            )
            dec = e._decide(signals, cls.reader._reg, cls.reader._threshold)
            cls.probes.setdefault(dec.action != "stop", z)
        assert len(cls.probes) == 2

    def session(self, needs_more):
        return self.reader.capture(
            "lab", 3, self.probes[needs_more], "source", expected=self.gen
        )

    def test_no_reread_and_exact_resume(self):
        s = self.session(True)
        with patch.object(
            s._cursor._sensor, "measure", wraps=s._cursor._sensor.measure
        ) as measure:
            self.assertEqual(s.advance(STOP, expected_pin=s.pin).status, "deferred")
            self.assertEqual(
                s.advance(HIGH, expected_pin="stale").status, "wrong_observation"
            )
            self.assertEqual(measure.call_count, 0)
            first = s.advance(LOW, expected_pin=s.pin)
            self.assertEqual(first.status, "pending")
            self.assertEqual(first.forecasts, ())
            self.assertEqual(first, s.advance(ADO, expected_pin=s.pin))
            self.assertEqual(s.advance(STOP, expected_pin=s.pin).measured, ())
            self.assertEqual(measure.call_count, 8)
            answer = s.advance(HIGH, expected_pin=s.pin)
            self.assertEqual(answer.measured[:8], first.measured)
            self.assertEqual(answer.decision, first.decision)
            self.assertEqual(len({j for j, _ in answer.measured}), 16)
            self.assertEqual(measure.call_count, 16)
            self.assertIs(answer, s.advance(HIGH, expected_pin=s.pin))
            self.assertEqual(s.advance(LOW, expected_pin=s.pin).forecasts, ())
            fresh = self.session(True)
            self.assertEqual(answer, fresh.advance(HIGH, expected_pin=fresh.pin))
            self.assertEqual(measure.call_count, 16)

    def test_stopped_read_stays_stopped(self):
        s = self.session(False)
        a = s.advance(LOW, expected_pin=s.pin)
        self.assertEqual(a.status, "evaluated")
        self.assertEqual(len(a.measured), 8)
        self.assertIs(a, s.advance(HIGH, expected_pin=s.pin))
        for f in a.forecasts:
            self.assertFalse(f.execution_permitted)
            self.assertIsNone(f.factual_authority)
            self.assertEqual(bool(f.frames), f.status == "inferred")
            with self.assertRaises(ValueError):
                self.memory.revise((f,), expected=self.gen)

    def test_revocation_and_corruption_stop_pending_and_cached_reads(self):
        memory, reader = build(self.rows)
        sessions = [
            reader.capture("lab", 3, z, "source", expected=memory.generation)
            for z in self.probes.values()
        ]
        for s in sessions:
            s.advance(LOW, expected_pin=s.pin)
        k = next(iter(memory._rows))
        w = memory._rows[k]
        memory._rows[k] = replace(w, group="other")
        for s in sessions:
            self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
            self.assertEqual(len(s._cursor.indices), 8)
        memory._rows[k] = w
        self.assertTrue(reader.current())
        pin = memory.revise(revoke=(w.receipt(),), expected=memory.generation)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            e.ErrorAttention(memory, "lab", 3, expected=pin)
        memory.revise((w,), expected=pin)
        for s in sessions:
            self.assertFalse(s.advance(HIGH, expected_pin=s.pin).forecasts)
            self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")

    def test_physical_scope_and_strict_chemistry(self):
        z = self.probes[True]
        for owner, cut, panel_value in (
            ("x", 3, z),
            ("lab", 4, z),
            ("lab", 3, self.rows[0].array()),
        ):
            with self.assertRaises(ValueError):
                self.reader.capture(owner, cut, panel_value, "s", expected=self.gen)
        s = self.session(True)
        with self.assertRaises(ValueError):
            s.advance(e.MetabolicState(True, 0.0), expected_pin=s.pin)
        self.assertFalse(s._cursor.indices)


class Evidence(unittest.TestCase):
    def test_exact_budget_control_and_oracle(self):
        loss = np.random.default_rng(12899).uniform(size=(8, 3))
        actions = np.array([0, 2, 1, 1, 0, 0, 2, 0])
        summary = b._allocation(loss, actions, 1.0)
        null = [loss[np.arange(8), list(p)].sum() for p in permutations(actions)]
        self.assertAlmostEqual(summary["matched"] ** 2, np.mean(null))
        self.assertAlmostEqual(summary["mean_blocks"], 12.0)
        self.assertLessEqual(
            summary["oracle_same_depth_counts"], np.sqrt(min(null)) + 1e-12
        )
        constant = b._allocation(loss, np.zeros(8, dtype=int), 1.0)
        self.assertAlmostEqual(constant["reduction"], 0.0)
        self.assertFalse(constant["pass"])
        self.assertEqual(constant["group_at_least_as_good"], 24)

    def test_new_prompts_and_groups(self):
        old = {
            t
            for s in (b.old.PRIMARY[0], b.old.REPEAT[0])
            for _, _, t in corpus(s, replication=b.old.REPEAT)
        }
        rows = list(capture.corpus(capture.SEEDS[0], replication=()))
        self.assertEqual(
            [sum(p == k for p, _, _ in rows) for k in ("fit", "cal", "test")],
            [16, 8, 16],
        )
        self.assertTrue(old.isdisjoint(t for _, _, t in rows))
        self.assertEqual(
            len({(p, k) for p, k, _ in rows}), len({k for _, k, _ in rows})
        )

    @unittest.skipUnless(
        os.environ.get("HKB_ERROR_TRACES"), "optional local HKB-09 measurements"
    )
    def test_verified_physical_prefixes(self):
        for seed in capture.SEEDS:
            _, meta = capture.load(
                Path(os.environ["HKB_ERROR_TRACES"]) / f"mesh-{seed}.npz"
            )
            self.assertEqual(meta["seed"], seed)
            self.assertEqual(meta["ticks"], 640)


if __name__ == "__main__":
    unittest.main()
