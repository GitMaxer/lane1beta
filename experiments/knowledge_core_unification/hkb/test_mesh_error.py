"""Invariant tests for HKB-09. The analytic panels are not evidence of native gain."""

import json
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


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel()
        cls.memory, cls.base = build(cls.rows)
        cls.pin = cls.memory.generation
        cls.guarded = e.ErrorAttention(
            cls.memory, "lab", 3, expected=cls.pin, conditional_sign=True, policy_only=True
        )

    def test_radius_uses_every_calibration_pair_with_its_chosen_action(self):
        reader = self.guarded
        _, cal = e._paired(self.memory, "lab", 3, self.pin)
        norms = []
        for pair in cal:
            s = reader.capture("lab", 3, pair[0, :2], "cal", expected=self.pin)
            out = s.advance(HIGH, expected_pin=s.pin)
            self.assertEqual(out.status, "evaluated")
            pred, _ = reader._model.decode(s._cursor)
            actual = pair[0, 2:] - pair[1, 2:]
            norms.append(np.linalg.norm(pred[0] - pred[1] - actual))
        self.assertAlmostEqual(reader.sign_envelope("policy").radius, max(norms))
        self.assertEqual(reader.sign_envelope("policy").samples, 8)
        self.assertEqual(self.base.sign_envelope("policy"), reader.sign_envelope("policy"))
        with self.assertRaises(ValueError):
            e.ErrorAttention(self.memory, "lab", 3, expected=self.pin, conditional_sign=True, policy_only=1)

    def test_session_pin_binds_radius_mode(self):
        reader = e.ErrorAttention(
            self.memory, "lab", 3, expected=self.pin, conditional_sign=True
        )
        z = self.rows[0].array()[:2]
        s = reader.capture("lab", 3, z, "same", expected=self.pin)
        other = self.guarded.capture("lab", 3, z, "same", expected=self.pin)
        self.assertNotEqual(s.pin, other.pin)
        reader._policy_only = True
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        self.assertFalse(s._cursor.indices)

    def test_strict_direction_margin(self):
        r = self.guarded
        radius = r.sign_envelope("policy").radius
        for v in (0.0, 0.9 * radius, radius):
            self.assertFalse(r.permits_direction(np.array([v, 0]), "stop"))
        self.assertTrue(r.permits_direction(np.array([radius, 1]), "global"))
        self.assertFalse(r.permits_direction(np.zeros((5, 256)), "variance"))
        with self.assertRaises(ValueError):
            e.ErrorAttention(self.memory, "lab", 3, expected=self.pin, policy_only=True)

    def test_guard_never_changes_withdrawal_or_overrides_a_prior_refusal(self):
        z = self.rows[0].array()[:2]
        a, b = [
            r.capture("lab", 3, z, "same", expected=self.pin)
            for r in (self.base, self.guarded)
        ]
        self.assertNotEqual(a.pin, b.pin)
        self.assertEqual(b.advance(HIGH, expected_pin=a.pin).status, "wrong_observation")
        self.assertEqual(b._cursor.indices, [])
        # Exercise the decision boundary independently of the synthetic panel's
        # channel quality. These predictions are not benchmark observations.
        reader = self.guarded
        dummy = np.ones((2, 5, 256))
        d = e.Decision("stop", 0.0, 1.0, (0.0, 0.0))
        ok, fail = e.Gate(0.1, 1.0, 1.0), e.Gate(2.0, 1.0, 1.0)
        gates = {key: ok for key in reader._gates}

        def infer():
            return tuple(reader._infer(b._cursor, d, b.pin))

        with (
            patch.object(reader, "_gates", gates),
            patch.object(reader, "_status", {k: "qualified" for k in e.MODES}),
            patch.object(reader._model, "decode", return_value=(dummy, None)),
        ):
            s, w = infer()
            self.assertEqual(s.status, "conditional_direction_refusal")
            self.assertFalse(s.frames)
            self.assertEqual(w.status, "inferred")
            gates["policy", "effect"] = fail
            self.assertEqual(infer()[0].status, "paired_calibration_refusal")
            dummy[0, 0, 0] += 2 + reader.sign_envelope("policy").radius
            self.assertEqual(infer()[0].status, "paired_calibration_refusal")
            gates["policy", "effect"] = ok
            s2, w2 = infer()
            self.assertEqual(w2, w)
            self.assertEqual(s2.status, "inferred")
            self.assertFalse(s2.execution_permitted)
            self.assertIsNone(s2.factual_authority)
            gates["stop", "withdraw"] = fail
            self.assertTrue(all(not f.frames for f in infer()))


class Amplitude(unittest.TestCase):
    def test_full_encoding_match_before_scaling_first_form(self):
        from experiments.knowledge_core_unification.hkb import mesh_error_amplitude as amp

        prompts = list(capture.corpus(amp.SEED, replication=()))
        cues = [(*row, 2, np.full(64, float(i))) for i, row in enumerate(prompts)]
        witnesses = [
            dict(partition=p, topic=t, bpe=n, prompt_sha=amp.sha256(s.encode()).hexdigest(),
                 cue_sha=amp.digest(v))
            for p, t, s, n, v in cues
            for _ in amp.MODES
        ]
        ref = dict(seed=amp.SEED, owner="owner", witnesses=witnesses)
        selected = amp._select(ref, "owner", cues, np.asarray)
        self.assertEqual(len(selected), 16)
        for j, scale in enumerate(amp.SCALES):
            for i, c in enumerate(cues[24::2]):
                row = selected[8 * j + i]
                self.assertEqual(row[:-1], c[:-1])
                np.testing.assert_array_equal(row[-1], scale * c[-1])
        with self.assertRaisesRegex(ValueError, "owner drift"):
            amp._select(ref, "another", cues, np.asarray)
        cues[1][-1][0] += 1.0
        with self.assertRaisesRegex(ValueError, "unscaled input mismatch"):
            amp._select(ref, "owner", cues, np.asarray)

    def test_action_and_depth_changes_differ(self):
        from experiments.knowledge_core_unification.hkb import mesh_error_amplitude as amp

        cost = np.array([[1, 2, 3], [3, 1, 2], [4, 4, 4], [4, 3, 2]])
        stats = amp._effects(cost, np.array([0, 2, 1, 2]), np.array([1, 1, 0, 2]))
        self.assertEqual(stats["changed_action"], 3)
        self.assertEqual(stats["changed_depth"], 2)
        self.assertEqual(stats["changes_helped"], 1)
        self.assertEqual(stats["changes_hurt"], 1)
        self.assertEqual(stats["changes_tied"], 1)
        self.assertEqual(stats["useful_extensions"], 2)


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
        template = b._allocation(loss, np.array([0, 1] * 4), 1.0)
        self.assertAlmostEqual(template["form_preserving_reduction"], 0.0)
        self.assertEqual(template["form_slot_action_counts"][0]["stop"], 4)
        self.assertEqual(template["form_slot_action_counts"][1]["global"], 4)
        self.assertEqual(template["group_at_least_as_good"], 24)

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
        from experiments.knowledge_core_unification.hkb import mesh_error_transfer as t

        root = Path(__file__).with_name("mesh_evidence")
        expected = json.loads((root / "error.json").read_text(encoding="utf-8"))
        transfer = json.loads((root / "transfer.json").read_text(encoding="utf-8"))
        for seed, ref, trial in zip(capture.SEEDS, expected["records"], transfer, strict=True):
            data, meta = capture.load(
                Path(os.environ["HKB_ERROR_TRACES"]) / f"mesh-{seed}.npz"
            )
            self.assertEqual(meta["seed"], seed)
            self.assertEqual(meta["ticks"], 640)
            result = b.evaluate(data, meta)
            summary = b.aggregate({"records": [result]})["records"][0]
            self.assertNotIn("decisions", summary)
            self.assertNotIn("actions", summary["primary"])
            for name in ("gate", "guard", "wave19"):
                self.assertNotIn("actual_direction_rows", summary[name]["direction_diagnostics"])
                self.assertNotIn("group_maxima", json.dumps(summary[name]))
            self.assertLessEqual(summary["wave19"]["both"], summary["guard"]["both"])
            self.assertLessEqual(summary["guard"]["both"], summary["gate"]["both"])
            self.assertEqual(summary["capture"]["mesh_sha"], ref["capture"]["mesh_sha"])
            self.assertAlmostEqual(summary["primary"]["error"], ref["primary"]["error"])
            self.assertEqual(summary["guard"]["status"], ref["guard"]["status"])
            self.assertEqual(summary["guard"]["outside_all"], ref["guard"]["outside_all"])
            check = t.evaluate(data, meta)
            self.assertEqual(check["restored"], 112)
            self.assertAlmostEqual(check["relative_gain"], trial["relative_gain"])
            self.assertAlmostEqual(
                check["scores"]["unchanged"]["roll"], summary["primary"]["error"]
            )
            shadow = data.copy()
            shadow[-32:, b.CUT:] *= -1
            self.assertEqual(b._rows(data, meta), b._rows(shadow, meta))


if __name__ == "__main__":
    unittest.main()
