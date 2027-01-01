"""HKB-10 contracts. Generated signals test invariants, not physical gains."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_accumulation as m
from experiments.knowledge_core_unification.hkb import mesh_accumulation_benchmark as b
from experiments.knowledge_core_unification.hkb import mesh_accumulation_capture as c
from experiments.knowledge_core_unification.hkb.mesh_error import Gate
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    ADO,
    HIGH,
    LOW,
    STOP,
    panel,
)
from experiments.knowledge_core_unification.hkb.test_mesh_error import build


def support(start=0, size=4):
    result = []
    for i in range(start, start + size):
        rng = np.random.default_rng(13000 + i)
        p = rng.normal(size=(2, 256))
        for mode, slope in zip(m.MODES, (0.45, 0.8), strict=True):
            z = list(p)
            for _ in range(5):
                z.append(0.1 + slope * z[-1])
            result.append(
                m.Witness.measured(
                    "lab", mode, f"external-{i}", f"x-{i // 2}", "support", 3, z
                )
            )
    return tuple(result)


class Geometry(unittest.TestCase):
    def test_linear_case_and_duplicate_key(self):
        z = np.zeros((2, 64))
        z[1, 0] = 4
        scale, op = m._operator(z)
        q = np.zeros((5, 64))
        q[:, 0] = [-10, 0, 1, 4, 17]
        rhs = np.column_stack((m._distance(q, z) / scale, np.ones(5)))
        w = m._simplex(rhs @ op)
        np.testing.assert_allclose(w[:, 1], [0, 0, 0.25, 1, 1], atol=1e-14)
        with self.assertRaises(ValueError):
            m._operator(np.vstack((z, z[0])))

    def test_nonnegative_mass_and_interpolation_at_capacity(self):
        rng = np.random.default_rng(13200)
        data = rng.standard_normal((m.MAX_PAIRS, 64))
        query = rng.standard_normal((15, 64))
        for n in (1, 8, m.MAX_PAIRS):
            z = data[:n]
            scale, op = m._operator(z)
            rhs = np.column_stack(
                (m._distance(np.vstack((z, query)), z) / scale, np.ones(n + len(query)))
            )
            w = m._simplex(rhs @ op)
            np.testing.assert_allclose(w[:n], np.eye(n), atol=1e-12)
            np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-12)
            self.assertTrue(np.all(w >= 0.0))
            errors = rng.standard_normal((n, 64))
            cap = np.linalg.norm(errors, axis=1).max()
            self.assertLessEqual(np.linalg.norm(w @ errors, axis=1).max(), cap + 1e-12)

    def test_alignment_separates_direction_from_gain(self):
        base = np.zeros((5, 2, 1, 1))
        actual, proposed = base.copy(), base.copy()
        actual[:, 0, 0, 0] = 1.0
        proposed[:, 0, 0, 0] = [1.0, 3.0, -0.5, 0.0, 2.0]
        audit = b._alignment(base, proposed, actual)
        self.assertEqual(audit["improved"], 1)
        self.assertEqual(audit["overshoot_or_tie"], 2)
        self.assertEqual(audit["nonpositive"], 1)
        self.assertEqual(audit["zero_step"], 1)
        self.assertAlmostEqual(
            1 + audit["squared_cost"] - audit["twice_alignment"],
            np.linalg.norm(actual - proposed) ** 2 / np.linalg.norm(actual) ** 2,
        )
        self.assertIsNone(b._alignment(base, proposed, base)["squared_cost"])

    def test_simplex_projection(self):
        projected = m._simplex(np.array([[0.7, 0.5, -0.2], [4.1, -2.0, -1.1]]))
        np.testing.assert_allclose(projected, [[0.6, 0.4, 0.0], [1.0, 0.0, 0.0]])


class Accumulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.reader = build(panel())
        cls.rows = support()
        cls.z = support(9, 1)[0].array()[:2]

    def setUp(self):
        self.m = m.AccumulatingMemory(self.reader)
        self.initial = self.m.generation

    def add(self, rows):
        return self.m.revise(rows, expected=self.m.generation)

    def capture(self, prefix=None):
        return self.m.capture(
            "lab",
            3,
            self.z if prefix is None else prefix,
            "query",
            expected=self.m.generation,
        )

    def test_update_compiles_only_new_residuals_and_preserves_every_anchor(self):
        original = self.reader._evidence
        with patch.object(self.reader, "capture", wraps=self.reader.capture) as calls:
            first = self.add(self.rows[:4])
            self.assertEqual(self.add(self.rows[:4]), first)
            self.add(self.rows[4:])
            self.assertEqual(calls.call_count, 4)
        self.assertEqual(self.reader._evidence, original)
        self.assertTrue(self.reader.current())
        for a, w in zip(self.rows[::2], self.rows[1::2], strict=True):
            session = self.capture(a.array()[:2])
            result = session.advance(HIGH, expected_pin=session.pin)
            key, baseline = m._pilot(self.reader, [result.base])
            updated = self.m._state.apply(key, baseline)
            np.testing.assert_array_equal(updated[:, 1], baseline[:, 1])
            np.testing.assert_allclose(
                updated[0, 0] - updated[0, 1], a.array()[2:] - w.array()[2:], atol=1e-10
            )
        self.assertEqual(self.m.allocation()["effects"], 4 * 5 * 256 * 8)
        with self.assertRaises(ValueError):
            self.m._state.keys[0, 0] = 123

    def test_shared_pilot_requires_complete_frozen_route(self):
        session = self.capture()
        base = session.advance(HIGH, expected_pin=session.pin).base
        self.assertEqual(base.status, "evaluated")
        for changed in (
            replace(base, status="pending"),
            replace(base, decision=None),
            replace(base, decision=replace(base.decision, action="unknown")),
            replace(base, measured=base.measured[:-1]),
            replace(base, measured=base.measured + base.measured[-1:]),
        ):
            with self.assertRaisesRegex(ValueError, "pilot"):
                m._pilot(self.reader, [changed])
        with (
            patch.object(self.reader, "current", return_value=False),
            self.assertRaisesRegex(ValueError, "current frozen reader"),
        ):
            m._pilot(self.reader, [base])

    def test_atomic_conflict_and_reversible_correction(self):
        start = self.add(self.rows)
        original = self.m._state
        a, b = self.rows[:2]
        frames = a.array().copy()
        frames[2:] *= -1
        altered = replace(a, values=frames.tobytes())
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.add((*support(12, 1), altered, b))
        self.assertEqual(self.m.generation, start)
        self.assertIs(self.m._state, original)
        pin = self.m.receipts()[a.source]
        with self.assertRaises(ValueError):
            self.m.revise(revoke=(pin, pin), expected=start)
        changed = self.m.revise((altered, b), expected=start, revoke=(pin,))
        self.assertNotEqual(start, changed)
        with self.assertRaises(ValueError):
            self.m.revise(revoke=(pin,), expected=changed)
        np.testing.assert_array_equal(self.m._state.errors[1:], original.errors[1:])
        self.assertFalse(np.array_equal(self.m._state.errors[0], original.errors[0]))
        final = self.m.revise(
            (a, b), expected=changed, revoke=(self.m.receipts()[a.source],)
        )
        self.assertNotEqual(final, start)
        np.testing.assert_array_equal(self.m._state.errors, original.errors)
        with self.assertRaises(ValueError):
            self.m.revise((a, b), expected=start)
        self.m.revise(revoke=tuple(self.m.receipts().values()), expected=final)
        self.assertEqual(self.m.allocation()["pairs"], 0)
        self.assertNotEqual(self.initial, self.m.generation)

    def test_no_aliases_or_self_teaching(self):
        a, b = self.rows[:2]
        prior = panel()[:2]
        cases = [
            (a,),
            (b, a),
            (replace(a, owner="other"), b),
            (a, replace(b, cut=4)),
            (a, replace(b, source="other")),
            (a, replace(b, group="other")),
            (a, self.rows[3]),
            (a, b, a, b),
            (replace(a, partition="fit"), b),
            (replace(a, values=b""), b),
            (m.Forecast("inferred", "gen", "sustain"), b),
            tuple(
                replace(w, source="new", group="new", partition="support")
                for w in prior
            ),
            tuple(replace(w, source=prior[0].source) for w in (a, b)),
            tuple(replace(w, group=prior[0].group) for w in (a, b)),
            (a, b, replace(a, source="alias"), replace(b, source="alias")),
        ]
        for pair in cases:
            with self.assertRaises(ValueError):
                self.add(pair)
            self.assertEqual(self.m.generation, self.initial)
        with self.assertRaises(ValueError):
            self.m.capture("other", 3, self.z, "x", expected=self.initial)

    def test_pilot_collision_is_transactional(self):
        a, b = self.rows[:2]
        used = self.reader._model.routes[0]
        block = next(i for i in range(64) if i not in used)
        second = []
        for w in (a, b):
            z = w.array().copy()
            z[0, block * 4] += 1
            second.append(replace(w, source="second", values=z.tobytes()))
        self.add((a, b))
        before = self.m.generation
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            self.add(tuple(second))
        self.assertEqual(before, self.m.generation)
        self.assertEqual(self.m.allocation()["pairs"], 1)

    def test_sessions_refuse_corrupt_state_and_stale_generation(self):
        old = self.capture()
        self.assertEqual(old.advance(HIGH, expected_pin=old.pin).status, "unchanged")
        self.add(self.rows)
        self.assertEqual(old.advance(HIGH, expected_pin=old.pin).status, "stale")
        session = self.capture()
        for state, pin, status in (
            (HIGH, old.pin, "wrong_observation"),
            (STOP, session.pin, "deferred"),
        ):
            result = session.advance(state, expected_pin=pin)
            self.assertEqual(result.status, status)
            self.assertIsNone(result.proposal)
        low = session.advance(LOW, expected_pin=session.pin)
        self.assertEqual(len(low.base.measured), 8)
        ready = session.advance(HIGH, expected_pin=session.pin)
        self.assertEqual(ready.base.measured[:8], low.base.measured)
        self.assertEqual(ready.base.decision, low.base.decision)
        if ready.status == "base_refusal":
            self.assertIsNone(ready.proposal)
        else:
            self.assertEqual(ready.proposal.status, "unqualified")
            self.assertFalse(ready.proposal.execution_permitted)
            self.assertIsNone(ready.proposal.factual_authority)
        self.m._state = replace(self.m._state, scale=123.0)
        self.assertFalse(self.m.current())
        self.assertEqual(
            session.advance(HIGH, expected_pin=session.pin).status, "stale"
        )
        with self.assertRaises(ValueError):
            self.add(self.rows)

    def test_restore_requires_trusted_generation_and_unchanged_reader(self):
        for rows in ((), self.rows):
            if rows:
                self.add(rows)
            pin = self.m.generation
            packet = self.m.checkpoint()
            restored = m.AccumulatingMemory.restore(self.reader, packet, expected=pin)
            self.assertEqual(restored.receipts(), self.m.receipts())
            self.assertEqual(restored.checkpoint(), packet)
            self.assertEqual(restored.allocation(), self.m.allocation())
            self.assertEqual(
                len(packet) + len(pin),
                sum(v for k, v in restored.allocation().items() if k != "pairs"),
            )
            for changed in (packet[:-1], packet + b"\x00", bytearray(packet)):
                with self.assertRaises(ValueError):
                    m.AccumulatingMemory.restore(self.reader, changed, expected=pin)
        with self.assertRaisesRegex(ValueError, "scope"):
            other = m.ErrorAttention(
                self.base,
                "lab",
                3,
                expected=self.base.generation,
                conditional_sign=True,
            )
            m.AccumulatingMemory.restore(other, packet, expected=pin)
        head = self.m.revise(revoke=tuple(self.m.receipts().values()), expected=pin)
        with self.assertRaises(ValueError):
            m.AccumulatingMemory.restore(self.reader, packet, expected=head)
        changed = packet[:-1] + bytes([packet[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "checkpoint drift"):
            m.AccumulatingMemory.restore(
                self.reader, changed, expected=m.sha256(changed).hexdigest()
            )

    def test_restart_does_not_need_old_witness_trajectories(self):
        self.add(self.rows[:4])
        pin, packet = self.m.generation, self.m.checkpoint()
        with patch.object(self.reader, "capture", wraps=self.reader.capture) as calls:
            other = m.AccumulatingMemory.restore(self.reader, packet, expected=pin)
            self.assertEqual(calls.call_count, 0)
            other.revise(self.rows[4:], expected=pin)
            self.assertEqual(calls.call_count, 2)
        self.add(self.rows[4:])
        self.assertEqual(self.m.generation, other.generation)
        self.assertEqual(self.m.checkpoint(), other.checkpoint())

    def test_base_revision_invalidates_all_derived_reads(self):
        base, reader = build(panel())
        memory = m.AccumulatingMemory(reader)
        memory.revise(self.rows, expected=memory.generation)
        s = memory.capture("lab", 3, self.z, "x", expected=memory.generation)
        s.advance(LOW, expected_pin=s.pin)
        base.revise(revoke=(base.receipts("sustain")[0],), expected=base.generation)
        self.assertFalse(memory.current())
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")

    def test_candidate_is_never_an_observation_or_an_authorized_forecast(self):
        # Force admission only to exercise the API, independent of fixture quality.
        _, reader = build(panel())
        reader._status = {k: "qualified" for k in m.MODES}
        reader._gates = {k: Gate(0.1, 1.0, 1.0) for k in reader._gates}
        reader._evidence = reader._derived_digest()
        memory = m.AccumulatingMemory(reader)
        gen = memory.revise(self.rows, expected=memory.generation)
        session = memory.capture("lab", 3, self.z, "query", expected=gen)
        value = session.advance(HIGH, expected_pin=session.pin)
        self.assertEqual(value.status, "diagnostic")
        self.assertEqual(value.proposal.status, "unqualified")
        self.assertIsNone(value.proposal.factual_authority)
        self.assertFalse(value.proposal.execution_permitted)
        self.assertEqual(value.base.forecasts[1].context, "withdraw")
        with self.assertRaises(ValueError):
            memory.revise((value.proposal, self.rows[1]), expected=gen)
        self.assertEqual(memory.generation, gen)


class Trial(unittest.TestCase):
    def test_panel_boundaries(self):
        schedule = list(c.corpus(c.SEEDS[0], replication=()))
        self.assertEqual(len(schedule), 48)
        self.assertEqual(len({t for _, _, t in schedule}), 48)
        topics = {}
        for part, topic, prompt in schedule:
            topics.setdefault(part, set()).add(topic)
        self.assertEqual(topics["support"], topics["revisit"])
        self.assertTrue(
            topics["transfer"].isdisjoint(
                topics["support"] | topics["fit"] | topics["cal"]
            )
        )

    def test_verdict_requires_all_three_checks(self):
        scores = {
            k: {"roll": 1.0, "correct": 6, "effect_error": 0.5} for k in b.CONTROLS
        }
        scores["nearest"]["effect_error"] = 0.4
        scores["accumulated"] = {"roll": 0.9, "correct": 6, "effect_error": 0.36}
        self.assertTrue(b._verdict(scores)["pass"])
        for key, value in (("correct", 5), ("roll", 1.1), ("effect_error", 0.39)):
            changed = {**scores, "accumulated": {**scores["accumulated"], key: value}}
            self.assertFalse(b._verdict(changed)["pass"])
        scores["nearest"]["effect_error"] = 0.0
        self.assertIsNone(b._verdict(scores)["gain"])

    def test_future_substitution_cannot_change_acquired_memory_or_forecasts(self):
        rows = list(panel())
        for part, start in (("support", 0), ("revisit", 8), ("transfer", 16)):
            for i, w in enumerate(support(start, 8)):
                group = ("past-" if part != "transfer" else "new-") + str(i // 4)
                rows.append(replace(w, partition=part, group=group))
        data = np.stack([np.vstack((w.array()[0], w.array())) for w in rows])
        meta = {
            "owner": "lab",
            "ticks": len(rows) * 8,
            "seed": 0,
            "mesh_sha": "fixture",
            "torch": "none",
            "numpy": np.__version__,
            "rollback_exact": True,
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
                for w in rows
            ],
        }
        original = b._trajectory
        snapshots = []

        def observe(*args):
            memory, history = original(*args)
            snapshots.append(
                (
                    memory.checkpoint(),
                    [s["transfer"]["accumulated"].tobytes() for s in history],
                    [s["revisit"].tobytes() for s in history],
                )
            )
            return memory, history

        with patch.object(b, "_trajectory", side_effect=observe):
            first = b.evaluate(data, meta)
            altered = data.copy()
            altered[-32::2, b.CUT :] *= -1
            second = b.evaluate(altered, meta)
        self.assertEqual(len(snapshots), 4)
        self.assertEqual(snapshots[:2], snapshots[2:])
        self.assertNotEqual(first["frozen_revisit"], second["frozen_revisit"])
        self.assertNotEqual(
            first["forward"]["stages"][-1]["transfer"],
            second["forward"]["stages"][-1]["transfer"],
        )
        self.assertEqual(first["influence"], second["influence"])
        self.assertEqual(first["influence"]["protected_checks"], 56)
        self.assertEqual(first["influence"]["inverted_and_restored"], 8)
        self.assertEqual(first["exact_restarts"], 8)
        self.assertTrue(first["revision"]["correction_exact"])
        with self.assertRaises(ValueError):
            altered[-2:, : b.CUT] = data[:2, : b.CUT]
            b._panels(altered, meta)

    @unittest.skipUnless(
        os.environ.get("HKB_ACCUMULATION_TRACES"), "optional physical HKB-10 replay"
    )
    def test_held_replay(self):
        root = Path(os.environ["HKB_ACCUMULATION_TRACES"])
        report = Path(__file__).with_name("mesh_evidence") / "accumulation.json"
        records = json.loads(report.read_text(encoding="utf-8"))["records"]
        alignment = report.with_name("accumulation_alignment.json")
        diagnostics = json.loads(alignment.read_text(encoding="utf-8"))
        for seed, ref, expected in zip(c.SEEDS, records, diagnostics, strict=True):
            data, meta = c.load(root / f"mesh-{seed}.npz")
            result, audit = b._trial(data, meta)
            self.assertEqual(audit["seed"], seed)
            for part in ("transfer", "revisit"):
                for key, value in expected[part].items():
                    self.assertAlmostEqual(audit[part][key], value)
            self.assertEqual(result["seed"], seed)
            self.assertEqual(result["mesh_sha"], ref["mesh_sha"])
            self.assertEqual(result["pass"], ref["pass"])
            self.assertAlmostEqual(result["gain"], ref["gain"])
            self.assertEqual(result["revision"], ref["revision"])
            for key in ("changed_pairs", "inverted_and_restored", "protected_checks"):
                self.assertEqual(result["influence"][key], ref["influence"][key])
            self.assertEqual(result["original_admissions"], ref["original_admissions"])
            self.assertEqual(result["ticks"], 768)
            self.assertTrue(result["same_final_reverse"])
            for side in ("forward", "reverse"):
                self.assertEqual(result[side]["retention"]["count"], 6)
                for i, stage in enumerate(result[side]["stages"], 1):
                    self.assertLess(stage["max_anchor_error"], 1e-8)
                    self.assertEqual(stage["allocation"]["pairs"], i * 2)


if __name__ == "__main__":
    unittest.main()
