"""HKB-11 contracts. Generated measurements exercise logic only."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_accumulation as m
from experiments.knowledge_core_unification.hkb import mesh_selectivity as s
from experiments.knowledge_core_unification.hkb import mesh_selectivity_audit as audit
from experiments.knowledge_core_unification.hkb import mesh_selectivity_benchmark as b
from experiments.knowledge_core_unification.hkb import mesh_selectivity_capture as c
from experiments.knowledge_core_unification.hkb.mesh_error import Gate
from experiments.knowledge_core_unification.hkb.test_mesh_accumulation import support
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    ADO,
    HIGH,
    LOW,
    STOP,
    panel,
)
from experiments.knowledge_core_unification.hkb.test_mesh_error import build


def tuning():
    return tuple(replace(w, partition="tune") for w in support(8, 12))


class Learning(unittest.TestCase):
    def test_topic_deletion_matches_independent_recompilation(self):
        rng = np.random.default_rng(13300)
        for n in (2, 4, 8, 64):
            keys = rng.uniform(-1, 1, (n, 64))
            query = np.vstack((keys, rng.normal(size=(8, 64))))

            def predict(k, query=query):
                scale, op = m._operator(k)
                rhs = np.column_stack(
                    (m._distance(query, k) / scale, np.ones(len(query)))
                )
                return op, rhs @ op

            op, raw = predict(keys)
            groups = tuple(j // 2 for j in range(n))
            folds = list(s._deletions(op, raw, groups))
            self.assertEqual(len(folds), n // 2 if n > 2 else 0)
            for keep, weights in folds:
                _, fresh = predict(keys[keep])
                np.testing.assert_allclose(weights, m._simplex(fresh), atol=1e-12)

    def test_crossfit_excludes_both_forms_and_scaling(self):
        x = np.random.default_rng(13301).normal(size=(12, 4))
        groups = np.repeat(np.arange(6), 2)
        energy = np.linspace(0.1, 4, 12)
        dot = energy * np.linspace(0.2, 0.8, 12)
        result = s._crossfit(x, energy, dot, groups)
        for g in range(6):
            held = groups == g
            changed, cost = dot.copy(), energy.copy()
            changed[held] *= -400
            cost[held] += 200
            other = s._crossfit(x, cost, changed, groups)
            np.testing.assert_array_equal(result[held], other[held])
            fit = s._fit(x[~held], energy[~held], dot[~held])
            np.testing.assert_array_equal(result[held], s._estimate(fit, x[held]))

    def test_agreement_can_select_and_can_abstain(self):
        groups = tuple(i // 2 for i in range(12))
        x = np.zeros((12, 4))
        x[::2, 0] = 1.0
        energy = np.ones(12)
        dot = np.tile([0.85, -0.5], 6)
        model = s._learn(x, energy, dot, groups)
        self.assertAlmostEqual(model.constant, 0.175)
        gains = model.gains(x)
        self.assertTrue((gains[::2] > 0.5).all())
        self.assertTrue((gains[1::2] == 0).all())
        self.assertTrue((gains <= 1).all())
        for cost, target in ((energy, -energy), (energy * 0, energy * 0)):
            blocked = s._learn(x, cost, target, groups)
            self.assertIsNone(blocked.cutoff)
            self.assertFalse(blocked.gains(x).any())

    def test_permutation_preserves_roles_and_counts_ties(self):
        base = np.zeros((12, 2, 1, 1))
        step = np.ones((12, 1, 1))
        gain = np.arange(12) / 12
        target = base.copy()
        target[:, 0, 0, 0] = gain
        ordered = b._permutation(base, target, step, gain)
        self.assertEqual(ordered["assignments"], 720)
        self.assertEqual(ordered["distinct"], 720)
        self.assertEqual(ordered["no_worse"], 1)
        repeated = b._permutation(base, target, step, np.tile([0.0, 1.0], 6))
        self.assertEqual(repeated["distinct"], 1)
        self.assertEqual(repeated["no_worse"], 720)
        self.assertEqual(repeated["mean_gain_by_role"], [0.0, 1.0])

    def test_fixed_budget_ranking_and_ties(self):
        schedules = audit._schedules()
        self.assertEqual(len(np.unique(schedules, axis=0)), 225)
        self.assertTrue((schedules.reshape(225, 6, 2).sum(axis=1) == 1).all())
        scores = {"tied": np.ones(12), "ideal": schedules[12]}
        effect = np.zeros((12, 1, 1))
        step = np.ones_like(effect)
        result = audit._diagnose(scores, step, effect, schedules[12, :, None, None])
        self.assertEqual(result["ranked"]["tied"]["tied_maxima"], 225)
        self.assertAlmostEqual(result["ranked"]["tied"]["error"], result["random_rms"])
        self.assertEqual(result["ranked"]["ideal"]["error"], 0)
        self.assertEqual(result["ranked"]["ideal"]["no_worse"], 1)
        self.assertEqual(result["oracle_error"], 0)
        self.assertEqual(result["independent_gain_floor"], 0)
        self.assertEqual(result["independent_gain_positive"], 4)
        mixed = np.tile([0.25, 2.0, -1.0, 0.0], 3)[:, None, None]
        step[3::4] = 0.0
        limit = audit._diagnose(scores, step, effect, mixed)
        self.assertAlmostEqual(
            limit["independent_gain_floor"], np.sqrt(6) / np.linalg.norm(mixed)
        )
        self.assertEqual(limit["independent_gain_positive"], 6)
        self.assertLessEqual(limit["independent_gain_floor"], limit["oracle_error"])
        with self.assertRaisesRegex(ValueError, "silent"):
            audit._diagnose(scores, step, effect, effect)

    def test_geometry_bound_includes_zero_edges_and_duplicate_vertices(self):
        # Triangle in a plane. Projections are interior, edge, origin and vertex.
        errors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        target = np.array(
            [[0.2, 0.3, 1.0], [1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [2.0, 0.0, 0.0]]
        )
        base = np.zeros_like(target)
        result = audit._geometry(errors, base, target)
        self.assertEqual(result["residual_rank"], 2)
        self.assertAlmostEqual(result["span_floor"], 1 / np.linalg.norm(target))
        self.assertAlmostEqual(
            result["convex_floor"], np.sqrt(4.5) / np.linalg.norm(target)
        )
        silent = audit._geometry(0 * errors, base, target)
        self.assertEqual(silent["residual_rank"], 0)
        self.assertAlmostEqual(silent["convex_floor"], 1.0)
        with self.assertRaises(ValueError):
            audit._geometry(np.ones((9, 3)), base, target)

    def test_no_pass_by_abstaining_or_ignoring_the_constant(self):
        methods = {
            k: {"effect_error": 0.5, "correct": 8, "roll": 0.1, "harmed": 2}
            for k in b.CONTROLS
        }
        methods["selective"] = {
            "effect_error": 0.45,
            "correct": 8,
            "roll": 0.1,
            "harmed": 1,
            "applied": 3,
            "count": 12,
        }
        self.assertTrue(b._verdict(methods)["pass"])
        for k, v in (
            ("applied", 0),
            ("applied", 11),
            ("harmed", 3),
            ("correct", 7),
            ("roll", 0.11),
        ):
            changed = {**methods, "selective": {**methods["selective"], k: v}}
            self.assertFalse(b._verdict(changed)["pass"])
        for control in b.CONTROLS:
            altered = {**methods, control: {**methods[control], "effect_error": 0.4}}
            self.assertFalse(b._verdict(altered)["pass"])
        methods["constant"]["effect_error"] = 0.0
        self.assertIsNone(b._verdict(methods)["relative_gain"])


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.reader = build(panel())
        cls.rows = support(0, 8)
        cls.tune = tuning()
        cls.z = support(24, 1)[0].array()[:2]

    def setUp(self):
        self.memory = m.AccumulatingMemory(self.reader)
        self.gen = self.memory.revise(self.rows, expected=self.memory.generation)

    def test_reorder_restart_and_no_tuning_as_support(self):
        packet = self.memory.checkpoint()
        a = s.SelectiveReader(self.memory, self.tune, expected=self.gen)
        self.assertEqual(self.memory.checkpoint(), packet)
        restored = m.AccumulatingMemory.restore(self.reader, packet, expected=self.gen)
        reordered = self.tune[4:] + self.tune[:4]
        other = s.SelectiveReader(restored, reordered, expected=self.gen)
        self.assertEqual(a.generation, other.generation)
        self.assertEqual(a._rule, other._rule)
        with self.assertRaises(ValueError):
            self.memory.revise(self.tune, expected=self.gen)
        self.assertEqual(self.memory.generation, self.gen)

    def test_calibration_rejects_relabelled_examples_and_malformed_pairs(self):
        for old in (self.rows, panel(), panel()[-2:]):
            forged = tuple(
                replace(w, source="novel", group=self.tune[0].group, partition="tune")
                for w in old[:2]
            )
            with self.assertRaisesRegex(ValueError, "overlap"):
                s.SelectiveReader(
                    self.memory, forged + self.tune[2:], expected=self.gen
                )
        for changed in (
            self.tune[:-1],
            self.tune[:-2],
            self.tune[::-1],
            self.rows,
            self.tune[:2] + self.tune[:-2],
            (replace(self.tune[0], owner="other"),) + self.tune[1:],
        ):
            with self.assertRaises(ValueError):
                s.SelectiveReader(self.memory, changed, expected=self.gen)
        self.assertEqual(self.memory.generation, self.gen)

    def test_selector_is_bound_to_calibration_and_memory(self):
        a = s.SelectiveReader(self.memory, self.tune, expected=self.gen)
        z = self.tune[0].array().copy()
        z[2:] *= -1
        altered = (replace(self.tune[0], values=z.tobytes()),) + self.tune[1:]
        other = s.SelectiveReader(self.memory, altered, expected=self.gen)
        self.assertNotEqual(a.generation, other.generation)
        first = a.capture("lab", 3, self.z, "query", expected=a.generation)
        second = other.capture("lab", 3, self.z, "query", expected=other.generation)
        self.assertEqual(
            first.advance(HIGH, expected_pin=second.pin).status, "wrong_observation"
        )
        self.assertEqual(first.advance(STOP, expected_pin=first.pin).status, "deferred")
        first.advance(LOW, expected_pin=first.pin)
        self.memory.revise(
            revoke=(self.memory.receipts()[self.rows[0].source],), expected=self.gen
        )
        self.assertFalse(a.current())
        self.assertEqual(first.advance(HIGH, expected_pin=first.pin).status, "stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            a.capture("lab", 3, self.z, "other", expected=a.generation)

    def test_corrupted_policy_fails_closed(self):
        controller = s.SelectiveReader(self.memory, self.tune, expected=self.gen)
        session = controller.capture(
            "lab", 3, self.z, "read", expected=controller.generation
        )
        controller._rule = replace(controller._rule, constant=9.0)
        self.assertFalse(controller.current())
        self.assertEqual(
            session.advance(HIGH, expected_pin=session.pin).status, "stale"
        )

    def test_refusal_precedes_any_correction(self):
        _, reader = build(panel())
        reader._status = {k: "insufficient_evidence" for k in m.MODES}
        reader._evidence = reader._derived_digest()
        memory = m.AccumulatingMemory(reader)
        gen = memory.revise(self.rows, expected=memory.generation)
        gate = s.SelectiveReader(memory, self.tune, expected=gen)
        session = gate.capture("lab", 3, self.z, "query", expected=gate.generation)
        with patch.object(s, "_features", side_effect=AssertionError("not admitted")):
            result = session.advance(HIGH, expected_pin=session.pin)
        self.assertEqual(result.status, "base_refusal")
        self.assertIsNone(result.gain)
        self.assertIsNone(result.proposal)

    def test_diagnostic_and_abstention_on_admitted_fixture(self):
        _, reader = build(panel())
        reader._status = {k: "qualified" for k in m.MODES}
        reader._gates = {k: Gate(0.1, 1.0, 1.0) for k in reader._gates}
        reader._evidence = reader._derived_digest()
        memory = m.AccumulatingMemory(reader)
        gen = memory.revise(self.rows, expected=memory.generation)
        gate = s.SelectiveReader(memory, self.tune, expected=gen)
        # Exercise both branches without tuning any measurement or live threshold.
        for gain in (0.0, 0.5):
            session = gate.capture("lab", 3, self.z, "read", expected=gate.generation)
            with patch.object(s._Rule, "gains", return_value=np.array([gain])):
                result = session.advance(HIGH, expected_pin=session.pin)
            self.assertEqual(result.gain, gain)
            if not gain:
                self.assertEqual(result.status, "abstained")
                self.assertIsNone(result.proposal)
                continue
            self.assertEqual(result.status, "diagnostic")
            self.assertEqual(result.proposal.status, "unqualified")
            self.assertFalse(result.proposal.execution_permitted)
            self.assertIsNone(result.proposal.factual_authority)
            key, base = m._pilot(reader, [result.base])
            full = memory._state.apply(key, base)
            np.testing.assert_allclose(
                result.proposal.frames, ((base + full) * 0.5)[0, 0], atol=1e-12
            )
            with self.assertRaises(ValueError):
                memory.revise((result.proposal, self.rows[1]), expected=gen)


def _fixture():
    observations = list(panel())
    for part, start, count in (
        ("support", 0, 8),
        ("tune", 8, 12),
        ("revisit", 20, 8),
        ("transfer", 28, 12),
    ):
        for i, w in enumerate(support(start, count)):
            topic = ("support" if part == "revisit" else part) + str(i // 4)
            observations.append(replace(w, partition=part, group=topic))
    data = np.stack([np.vstack((w.array()[0], w.array())) for w in observations])
    meta = {
        "owner": "lab",
        "seed": 0,
        "mesh_sha": "fixture",
        "rollback_exact": True,
        "torch": "none",
        "numpy": np.__version__,
        "ticks": len(data) * 8,
        "probe": {
            "arms": {
                k: {"state": vars(v)}
                for k, v in (
                    ("normal", HIGH),
                    ("empty", STOP),
                    ("atp", LOW),
                    ("ado", ADO),
                )
            }
        },
        "witnesses": [
            {
                "topic": w.group,
                "prompt_sha": w.source,
                "partition": w.partition,
                "mode": w.context,
                "spikes": [0] * 8,
            }
            for w in observations
        ],
    }
    return data, meta


class Trial(unittest.TestCase):
    def test_schedule_and_disjoint_groups(self):
        for seed in c.SEEDS:
            schedule = tuple(c.corpus(seed, replication=()))
            self.assertEqual(len(schedule), 64)
            self.assertEqual(len({row[2] for row in schedule}), 64)
            topics = {}
            for part, topic, _ in schedule:
                topics.setdefault(part, set()).add(topic)
            self.assertEqual(topics.pop("revisit"), topics["support"])
            self.assertEqual(
                sum(map(len, topics.values())), len(set.union(*topics.values()))
            )

    def test_unknown_targets_cannot_change_pins_decisions_or_predictions(self):
        data, meta = _fixture()
        cycles = b._cycles
        observed = []

        def capture(*args):
            selector, history = cycles(*args)
            observed.append(
                tuple(
                    (
                        h["pin"],
                        tuple(
                            a.tobytes()
                            for p in ("transfer", "revisit")
                            for report in h[p][:2]
                            for a in report.values()
                        ),
                    )
                    for h in history
                )
            )
            return selector, history

        with patch.object(b, "_cycles", side_effect=capture):
            original = b.evaluate(data, meta)
            altered = data.copy()
            altered[-40::2, 3:] *= -1
            changed = b.evaluate(altered, meta)
        self.assertEqual(len(observed), 2)
        self.assertEqual(len(observed[0]), 4)
        self.assertEqual(observed[0], observed[1])
        self.assertNotEqual(original["transfer"], changed["transfer"])
        self.assertNotEqual(original["revisit"], changed["revisit"])
        self.assertEqual(
            original["revision"], {"stale_sessions": 20, "restored_exact": True}
        )
        self.assertEqual(original["retention"]["count"], 6)
        self.assertEqual(original["transfer"]["permutation"]["assignments"], 720)
        self.assertEqual(original["admissions"], changed["admissions"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            altered[-2:, :3] = data[:2, :3]
            b._panels(altered, meta, tune=12, transfer=12)

    @unittest.skipUnless(
        os.environ.get("HKB_SELECTIVITY_TRACES"), "optional HKB-11 physical replay"
    )
    def test_local_replay(self):
        root = Path(os.environ["HKB_SELECTIVITY_TRACES"])
        path = Path(__file__).with_name("mesh_evidence") / "selectivity.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        for seed, ref in zip(c.SEEDS, report["records"], strict=True):
            result = b.evaluate(*c.load(root / f"mesh-{seed}.npz"))
            self.assertEqual(result["seed"], seed)
            self.assertEqual(result["ticks"], 1024)
            measured = audit.evaluate(*c.load(root / f"mesh-{seed}.npz"))
            self.assertEqual(measured["assignments"], 225)
            self.assertEqual(measured["mesh_sha"], result["mesh_sha"])
            self.assertAlmostEqual(
                measured["frozen_error"],
                result["transfer"]["methods"]["frozen"]["effect_error"],
            )
            self.assertEqual(result["exact_restarts"], 4)
            for k in (
                "pass",
                "checks",
                "revision",
                "admissions",
                "mesh_sha",
                "best_control",
            ):
                self.assertEqual(result[k], ref[k])
            self.assertAlmostEqual(result["relative_gain"], ref["relative_gain"])
            for part in ("transfer", "revisit"):
                for method, expected in ref[part]["methods"].items():
                    stats = result[part]["methods"][method]
                    for k in ("applied", "harmed", "helped", "correct"):
                        self.assertEqual(stats[k], expected[k])
                    for k in ("effect_error", "roll", "mean_gain"):
                        self.assertAlmostEqual(stats[k], expected[k])


if __name__ == "__main__":
    unittest.main()
