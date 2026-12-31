"""Contracts for the detached HKB-08 reader. Generated panels test invariants only."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments.knowledge_core_unification.hkb import mesh_attention as m
from experiments.knowledge_core_unification.hkb import mesh_attention_capture as capture
from experiments.knowledge_core_unification.hkb.mesh_memory import (
    MeshMemory,
    Witness,
    direct,
)

HIGH = m.MetabolicState(1.0, 0.0)
LOW = m.MetabolicState(0.5, 0.0)
ADO = m.MetabolicState(1.0, 0.5)
STOP = m.MetabolicState(0.1, 0.0)


def panel(*, sparse=False):
    rng = np.random.default_rng(12833)
    rows = []
    for i in range(24):
        part = "fit" if i < 16 else "cal"
        p = rng.normal(size=(2, 256))
        if sparse:
            p[:, 4:] = 0.0
        for mode, slope in zip(m.MODES, (0.8, 0.45), strict=True):
            z = [*p]
            for _ in range(5):
                z.append(0.1 + slope * z[-1])
            rows.append(
                Witness.measured("lab", mode, str(i), f"{part}-{i // 2}", part, 3, z)
            )
    return tuple(rows)


def build(rows):
    memory = MeshMemory("lab", 256, 3, 5, rms=True)
    generation = memory.revise(rows, expected=memory.generation)
    return memory, m.MeshAttention(memory, "lab", 3, expected=generation)


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory, cls.reader = build(panel())
        cls.fit, _ = m._paired(cls.memory, "lab", 3, cls.memory.generation)
        cls.prefix = np.random.default_rng(12837).normal(size=(2, 256))

    def test_trace_reduction_is_actual_posterior_drop(self):
        policy = self.reader._policy
        seen = [3, 9]
        values = m._pack(self.prefix)[seen]
        n = len(policy.x)
        design = policy.x[:, seen].reshape(n, -1)
        d = np.sum((design - (values - policy.center[seen]).ravel()) ** 2, axis=1)
        k = np.exp(-2 * (d - d.min()) / np.median(d))
        w = 0.35 + 0.65 * k / k.mean()
        prior = np.diag(w) - np.outer(w, w) / w.sum()

        def remaining(group):
            x = policy.x[:, seen + [group]].reshape(n, -1)
            posterior = np.linalg.solve(
                np.eye(n) + prior @ x @ x.T / policy.ridge, prior
            )
            return np.trace(posterior @ policy.response)

        expected = min((i for i in range(64) if i not in seen), key=remaining)
        self.assertEqual(policy.choose(seen, values), expected)

    def test_unopened_values_and_identity_do_not_affect_path_or_hypothesis(self):
        def probe(z, source):
            session = self.reader.capture(
                "lab", 3, z, source, expected=self.memory.generation
            )
            answer = session.advance(HIGH, expected_pin=session.pin)
            frames, _ = session._cursor.decode(self.reader._policy, self.reader._paths)
            return answer, frames

        result, z = probe(self.prefix, "one")
        other = m._pack(self.prefix.copy())
        mask = np.ones(64, dtype=bool)
        mask[[i for i, _ in result.measured]] = False
        other[mask] = 123.0
        changed, z2 = probe(m._unpack(other), "two")
        self.assertNotEqual(result.pin, changed.pin)
        self.assertEqual(result.measured, changed.measured)
        np.testing.assert_array_equal(z, z2)

    def test_exact_full_and_same_mask_direct(self):
        policy = self.reader._policy
        cur = m._Cursor(m._Sensor(self.prefix))
        for budget in (8, 64):
            cur.advance(policy, budget)
            p, w = policy.complete(cur.indices, cur.values)
            np.testing.assert_array_equal(m._pack(p)[cur.indices], cur.values)
            forecast = m._direct(self.fit[:, :, 2:], w)
            for i, path in enumerate(self.reader._paths):
                x = self.fit[:, i].copy()
                unmeasured = np.repeat(~np.isin(np.arange(64), cur.indices), 4)
                x[:, :2, unmeasured] = 0.0
                query = self.prefix.copy()
                query[:, unmeasured] = 0.0
                np.testing.assert_allclose(
                    forecast[i], direct(x, query[None])[0], atol=1e-11
                )
                if budget == 64:
                    np.testing.assert_array_equal(self.prefix, p)
                    np.testing.assert_array_equal(
                        cur.decode(policy, self.reader._paths)[0][i],
                        path.predict(self.prefix[None])[0],
                    )

    def test_calibration_never_fits_attention(self):
        rows = panel()

        def alter(w):
            z = w.array().copy()
            z[2:] *= -1.0
            return replace(w, values=z.tobytes())

        _, changed = build(tuple(alter(w) if w.partition == "cal" else w for w in rows))
        for field in ("center", "x", "response"):
            a = getattr(self.reader._policy, field)
            np.testing.assert_array_equal(a, getattr(changed._policy, field))
            with self.assertRaises(ValueError):
                a.setflags(write=True)
        self.assertNotEqual(self.reader._scores, changed._scores)
        session = changed.capture(
            "lab", 3, self.prefix, "sample", expected=changed._memory.generation
        )
        ans = session.advance(LOW, expected_pin=session.pin)
        self.assertTrue(
            all(not f.frames and f.status.endswith("refusal") for f in ans.forecasts)
        )

    def test_adaptive_vs_global_and_target_dependence(self):
        def order(policy, z, local=True):
            cur = m._Cursor(m._Sensor(z))
            cur.advance(policy, 8, local=local)
            return tuple(cur.indices)

        p = self.reader._policy
        prefixes = self.fit[:6, 0, :2]
        self.assertEqual(len({order(p, x, False) for x in prefixes}), 1)
        self.assertGreater(len({order(p, x) for x in prefixes}), 1)
        shuffled = self.fit.copy()
        shuffled[:, :, 2:] = self.fit[::-1, :, 2:]
        q = m._Policy.fit(shuffled)
        self.assertNotEqual(order(p, self.prefix), order(q, self.prefix))

    def test_zero_signal_has_finite_deterministic_design(self):
        p = m._Policy.fit(np.zeros((8, 2, 7, 256)))
        c = m._Cursor(m._Sensor(np.zeros((2, 256))))
        c.advance(p, 8)
        self.assertEqual(c.indices, list(range(8)))
        self.assertFalse(p.complete(c.indices, c.values)[0].any())


class Continuation(unittest.TestCase):
    def setUp(self):
        self.rows = panel(sparse=True)
        self.memory, self.reader = build(self.rows)
        self.x = self.rows[0].array()[:2].copy()
        self.pin = self.memory.generation

    def session(self):
        return self.reader.capture("lab", 3, self.x, "sensor", expected=self.pin)

    def test_no_reread_and_no_authority(self):
        s = self.session()
        other = self.session()
        self.x[:] = 0.0
        with patch.object(
            s._cursor._sensor, "measure", wraps=s._cursor._sensor.measure
        ) as read:
            self.assertEqual(s.advance(STOP, expected_pin=s.pin).status, "deferred")
            self.assertEqual(
                s.advance(HIGH, expected_pin="bad").status, "wrong_observation"
            )
            self.assertEqual(read.call_count, 0)
            mid = s.advance(LOW, expected_pin=s.pin)
            self.assertEqual(mid, s.advance(ADO, expected_pin=s.pin))
            self.assertEqual(s.advance(STOP, expected_pin=s.pin).measured, ())
            self.assertEqual(read.call_count, 8)
            end = s.advance(HIGH, expected_pin=s.pin)
            self.assertEqual(end.measured[:8], mid.measured)
            self.assertEqual(end, other.advance(HIGH, expected_pin=other.pin))
            self.assertEqual(s.advance(LOW, expected_pin=s.pin).forecasts, ())
            self.assertEqual(end, s.advance(HIGH, expected_pin=s.pin))
            self.assertEqual(read.call_count, 16)
            self.assertEqual(len({i for i, _ in end.measured}), 16)
        for f in end.forecasts:
            self.assertEqual(f.status, "inferred")
            self.assertEqual(np.shape(f.frames), (5, 256))
            self.assertFalse(f.execution_permitted)
            self.assertIsNone(f.factual_authority)
            with self.assertRaises(ValueError):
                self.memory.revise((f,), expected=self.pin)

    def test_revocation_invalidates_paused_and_restored_sessions(self):
        s = self.session()
        s.advance(LOW, expected_pin=s.pin)
        original = self.memory.channel(m.MODES[1])
        self.assertEqual(self.memory.revise(self.rows, expected=self.pin), self.pin)
        revoked = self.memory.revise(
            revoke=(self.rows[0].receipt(),), expected=self.pin
        )
        self.assertIs(original, self.memory.channel(m.MODES[1]))
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        with self.assertRaises(ValueError):
            m.MeshAttention(self.memory, "lab", 3, expected=revoked)
        self.memory.revise((self.rows[0],), expected=revoked)
        self.assertFalse(self.reader.current())
        self.assertFalse(s.advance(HIGH, expected_pin=s.pin).forecasts)
        with self.assertRaises(ValueError):
            self.session()

    def test_corrupt_evidence_or_channel_blocks_resume(self):
        s = self.session()
        s.advance(LOW, expected_pin=s.pin)
        original = self.memory.channel("sustain")
        self.memory._channels["sustain"] = replace(
            original, path=replace(original.path, history=1.-original.path.history))
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        self.assertEqual(len(s._cursor.indices), 8)
        self.memory._channels["sustain"] = original
        key = next(k for k in self.memory._rows if k[0] == "sustain")
        witness = self.memory._rows[key]
        self.memory._rows[key] = replace(witness, group="changed")
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        self.assertEqual(len(s._cursor.indices), 8)
        self.memory._rows[key] = witness
        with self.assertRaises(ValueError):
            s.advance(m.MetabolicState(True, 0.), expected_pin=s.pin)

    def test_scope_and_shape(self):
        for owner, cut, x in (
            ("x", 3, self.x),
            ("lab", 4, self.x),
            ("lab", 3, self.rows[0].array()),
            ("lab", 3, self.x * np.nan),
        ):
            with self.assertRaises(ValueError):
                self.reader.capture(owner, cut, x, "sensor", expected=self.pin)
        with self.assertRaises(ValueError):
            self.memory.snapshot("x", "sustain", 3, expected=self.pin)
        with self.assertRaises(ValueError):
            self.memory.snapshot("lab", "sustain", 3, expected="stale")

    def test_pairs_must_share_prefix_and_source(self):
        for bad in (
            replace(self.rows[0], source="another"),
            replace(self.rows[0], values=self.rows[2].values),
        ):
            with self.assertRaisesRegex(ValueError, "paired evidence"):
                build((bad, *self.rows[1:]))


class PairedEffect(unittest.TestCase):
    def setUp(self):
        self.rows = panel(sparse=True)
        self.memory, self.original = build(self.rows)
        self.pin = self.memory.generation
        self.reader = m.MeshAttention(
            self.memory, "lab", 3, expected=self.pin, paired=True
        )

    def test_equal_observations_and_separate_pins(self):
        def capture(reader):
            return reader.capture(
                "lab", 3, self.rows[0].array()[:2], "stimulus", expected=self.pin
            )

        original = capture(self.original)
        paired = capture(self.reader)
        self.assertNotEqual(original.pin, paired.pin)
        self.assertEqual(
            paired.advance(HIGH, expected_pin=original.pin).status, "wrong_observation"
        )
        for state in (LOW, HIGH):
            base = original.advance(state, expected_pin=original.pin)
            new = paired.advance(state, expected_pin=paired.pin)
            self.assertEqual(base.measured, new.measured)
            self.assertEqual(base.forecasts[1].frames, new.forecasts[1].frames)
        fresh = capture(self.reader)
        self.assertEqual(new, fresh.advance(HIGH, expected_pin=fresh.pin))
        self.assertEqual(
            self.reader.allocation() - self.original.allocation(), 16 * 5 * 256 * 8
        )
        with self.assertRaises(ValueError):
            self.reader._effect.setflags(write=True)

    def test_effect_linearity_and_outlier_clip(self):
        fit, _ = m._paired(self.memory, "lab", 3, self.pin)
        policy = self.reader._policy
        cur = m._Cursor(m._Sensor(np.full((2, 256), 1e5)))
        cur.advance(policy, 8)
        prediction, _ = cur.decode(policy, self.reader._paths)
        w = m._standard_weights(policy, cur)
        self.assertGreater(
            np.linalg.norm(m._standard_weights(policy, cur, clip=False)),
            100 * np.linalg.norm(w),
        )
        direct = m._direct(fit[:, :, 2:], w)
        response = m._compose(prediction, self.reader._effect, w)
        np.testing.assert_array_equal(response[1], prediction[1])
        np.testing.assert_allclose(
            response[0] - response[1], direct[0] - direct[1], atol=1e-12
        )
        self.assertTrue(np.all(np.isfinite(response)))

    def test_silent_intervention_cannot_qualify(self):
        rows = tuple(
            replace(w, values=self.rows[i - i % 2].values)
            for i, w in enumerate(self.rows)
        )
        memory, _ = build(rows)
        reader = m.MeshAttention(
            memory, "lab", 3, expected=memory.generation, paired=True
        )
        self.assertIsNone(reader.calibration(8, "effect").error)
        self.assertFalse(reader.calibration(8, "effect").passed)
        s = reader.capture(
            "lab", 3, rows[0].array()[:2], "same", expected=memory.generation
        )
        answer = s.advance(LOW, expected_pin=s.pin)
        self.assertEqual(answer.forecasts[0].status, "paired_calibration_refusal")
        self.assertEqual(answer.forecasts[0].frames, ())


class CaptureProtocol(unittest.TestCase):
    def test_new_objects_and_templates(self):
        from experiments.knowledge_core_unification.hkb.mesh_capture import corpus

        def held(seed):
            return [
                (k, t.replace(k, "{}"))
                for p, k, t in corpus(seed, replication=capture.REPEAT)
                if p == "test"
            ]

        for col in (0, 1):
            a, b = [
                {pair[col] for pair in held(s)}
                for s in (capture.PRIMARY[0], capture.REPEAT[0])
            ]
            self.assertTrue(a.isdisjoint(b))

    @unittest.skipUnless(
        os.environ.get("HKB_ATTENTION_TRACES"), "optional HKB-08 local traces"
    )
    def test_measured_capture(self):
        base = Path(os.environ["HKB_ATTENTION_TRACES"])
        for seed in capture.PRIMARY + capture.REPEAT:
            data, meta = capture.load(base / f"mesh-{seed}.npz")
            self.assertEqual(seed, meta["seed"])
            self.assertEqual(len(data), 64)


if __name__ == "__main__":
    unittest.main()
