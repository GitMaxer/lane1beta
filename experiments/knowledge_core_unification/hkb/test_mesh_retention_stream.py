"""Online HKB-13 revision and contribution accounting contracts."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_retention_audit as audit
from experiments.knowledge_core_unification.hkb import mesh_retention_capture as capture
from experiments.knowledge_core_unification.hkb.mesh_accumulation import (
    AccumulatingMemory,
)
from experiments.knowledge_core_unification.hkb.mesh_admission import verified_reader
from experiments.knowledge_core_unification.hkb.mesh_retention import (
    RetainedReader,
    _Prior,
)
from experiments.knowledge_core_unification.hkb.mesh_retention_stream import (
    RetentionStream,
)
from experiments.knowledge_core_unification.hkb.test_mesh_accumulation import support
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    HIGH,
    LOW,
    panel,
)
from experiments.knowledge_core_unification.hkb.test_mesh_error import build
from experiments.knowledge_core_unification.hkb.test_mesh_retention import (
    fixture,
    verify_rows,
)
from experiments.knowledge_core_unification.hkb.test_mesh_selectivity import tuning


class Updates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base, cls.default = build(panel())
        cls.verification = verify_rows()
        cls.reader = verified_reader(
            base, "lab", 3, cls.verification, expected=base.generation
        )
        cls.tuning = tuning()
        cls.rows = support(0, 8)
        cls.query = support(55, 1)[0].array()[:2]

    def setUp(self):
        self.stream = RetentionStream(self.reader, self.tuning)

    def revise(self, rows=(), revoke=()):
        return self.stream.revise(
            rows,
            verification=self.verification,
            expected=self.stream.generation,
            revoke=revoke,
        )

    def session(self):
        reader = self.stream.reader
        return reader.capture("lab", 3, self.query, "query", expected=reader.generation)

    def test_exact_cold_parity_and_no_replay_after_first_fit(self):
        self.assertIsNone(self.stream.reader)
        cold = AccumulatingMemory(self.reader)
        for end in (4, 8, 12, 16):
            rows = self.rows[end - 4 : end]
            gen = cold.revise(rows, expected=cold.generation)
            reference = RetainedReader(
                cold, self.rows[:end], self.tuning, self.verification, expected=gen
            )
            with (
                patch.object(_Prior, "fit", side_effect=AssertionError("refit")),
                patch.object(
                    self.reader, "capture", wraps=self.reader.capture
                ) as calls,
            ):
                self.revise(rows)
            seen = [entry.args[3] for entry in calls.call_args_list]
            self.assertCountEqual(
                seen, [w.source for w in rows[::2] + self.verification[::2]]
            )
            self.assertEqual(self.stream.reader.generation, reference.generation)
            self.assertEqual(self.stream.receipts(), cold.receipts())
            self.assertEqual(
                self.stream.reader.correction_passed, reference.correction_passed
            )

    def test_idempotence_and_atomic_failure_after_preparation(self):
        gen = self.revise(self.rows[:4])
        old = self.stream.reader
        session = self.session()
        before = session.advance(HIGH, expected_pin=session.pin)
        self.assertEqual(self.revise(self.rows[:4]), gen)
        self.assertIs(self.stream.reader, old)
        with (
            patch.object(
                RetainedReader,
                "_bind",
                side_effect=ValueError("injected check failure"),
            ),
            self.assertRaisesRegex(ValueError, "injected check"),
        ):
            self.revise(self.rows[4:8])
        self.assertIs(self.stream.reader, old)
        self.assertEqual(self.stream.generation, gen)
        self.assertEqual(session.advance(HIGH, expected_pin=session.pin), before)
        self.assertEqual(len(self.stream.receipts()), 2)
        self.revise(self.rows[4:8])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.stream.revise(
                self.rows[8:], verification=self.verification, expected=gen
            )

    def test_late_overlap_and_wrong_verification_cannot_revoke(self):
        gen = self.revise(self.rows[:4])
        token = self.stream.receipts()[self.rows[0].source]
        for pair in (
            tuple(
                replace(w, partition="support", source="renamed", group="different")
                for w in self.tuning[:2]
            ),
            tuple(replace(w, group=self.tuning[0].group) for w in self.rows[4:6]),
            tuple(replace(w, source=self.tuning[0].source) for w in self.rows[4:6]),
            tuple(replace(w, group=self.verification[0].group) for w in self.rows[4:6]),
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.revise(pair, (token,))
            self.assertEqual(self.stream.generation, gen)
        changed = (
            tuple(replace(w, group="other") for w in self.verification[:4])
            + self.verification[4:]
        )
        with self.assertRaisesRegex(ValueError, "verification"):
            self.stream.revise(verification=changed, expected=gen, revoke=(token,))
        self.assertEqual(self.stream.generation, gen)
        self.assertEqual(self.stream.receipts()[self.rows[0].source], token)

    def test_replacement_does_not_reuse_code_by_name(self):
        self.revise(self.rows)
        original = self.stream.reader
        old = self.stream.receipts()[self.rows[0].source]
        new = tuple(
            replace(w, group=self.rows[0].group, source=self.rows[0].source)
            for w in support(64, 1)
        )
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.revise(new)
        self.revise(new, (old,))
        self.assertFalse(original.current())
        cold = AccumulatingMemory(self.reader)
        cold.revise(self.rows, expected=cold.generation)
        gen = cold.revise(new, revoke=(old,), expected=cold.generation)
        reference = RetainedReader(
            cold, new + self.rows[2:], self.tuning, self.verification, expected=gen
        )
        self.assertEqual(self.stream.reader.generation, reference.generation)
        with self.assertRaisesRegex(ValueError, "revocation"):
            self.revise(revoke=(old,))

    def test_revoke_to_empty_expires_sessions_and_allows_restart(self):
        gen = self.revise(self.rows[:4])
        previous = self.stream.reader
        session = self.session()
        session.advance(LOW, expected_pin=session.pin)
        self.revise(revoke=tuple(self.stream.receipts().values()))
        self.assertIsNone(self.stream.reader)
        self.assertEqual(self.stream.receipts(), {})
        self.assertFalse(previous.current())
        self.assertNotEqual(gen, self.revise(self.rows[:4]))
        self.assertNotEqual(previous.generation, self.stream.reader.generation)
        self.assertEqual(
            session.advance(HIGH, expected_pin=session.pin).status, "stale"
        )

    def test_checkpoint_can_continue_without_replaying_support(self):
        for end in (0, 4, 12):
            if end:
                self.revise(self.rows[:end])
            packet = self.stream.checkpoint()
            with patch.object(
                self.reader, "capture", wraps=self.reader.capture
            ) as calls:
                reopened = RetentionStream.restore(
                    self.reader,
                    self.tuning,
                    self.verification,
                    packet,
                    expected=self.stream.generation,
                )
            touched = {call.args[3] for call in calls.call_args_list}
            self.assertTrue(touched.isdisjoint(w.source for w in self.rows))
            self.assertEqual(reopened.checkpoint(), packet)
            self.assertEqual(reopened.receipts(), self.stream.receipts())
            delta = self.rows[end : end + 4]
            actual = reopened.revise(
                delta, verification=self.verification, expected=reopened.generation
            )
            self.assertEqual(actual, self.revise(delta))
            self.assertEqual(reopened.reader.generation, self.stream.reader.generation)
            self.assertEqual(reopened.checkpoint(), self.stream.checkpoint())

    def test_trusted_generation_covers_codes_memory_and_calibration(self):
        gen = self.revise(self.rows[:4])
        packet = self.stream.checkpoint()
        self.assertEqual(
            len(packet) - len(self.stream._memory.checkpoint()), 33 + 2 * 4 * 8
        )

        def reopen(raw, expected=gen, rows=self.tuning):
            return RetentionStream.restore(
                self.reader, rows, self.verification, raw, expected=expected
            )

        for i in (0, 1, 33, 96, -1):
            changed = bytearray(packet)
            changed[i] ^= 1
            with self.assertRaises(ValueError):
                reopen(bytes(changed))
        with self.assertRaises(ValueError):
            reopen(
                packet,
                rows=tuple(replace(w, partition="tune") for w in support(64, 12)),
            )
        gen2 = self.revise(self.rows[4:8])
        with self.assertRaises(ValueError):
            reopen(packet, expected=gen2)
        with self.assertRaises(ValueError):
            reopen(packet[:5])

    def test_tampered_exclusions_and_unverified_reader(self):
        with self.assertRaisesRegex(ValueError, "verified"):
            RetentionStream(self.default, self.tuning)
        self.revise(self.rows[:4])
        self.stream._reserved = frozenset()
        self.assertFalse(self.stream.current())
        with self.assertRaisesRegex(ValueError, "stale"):
            self.revise(self.rows[4:8])

    def test_profile_invalidation_stops_incremental_updates(self):
        base, _ = build(panel())
        reader = verified_reader(
            base, "lab", 3, self.verification, expected=base.generation
        )
        stream = RetentionStream(reader, self.tuning)
        gen = stream.revise(
            self.rows, verification=self.verification, expected=stream.generation
        )
        active = stream.reader
        base.revise(revoke=(base.receipts("sustain")[0],), expected=base.generation)
        self.assertFalse(active.current())
        self.assertFalse(stream.current())
        with self.assertRaisesRegex(ValueError, "stale"):
            stream.revise(self.rows, verification=self.verification, expected=gen)


class Attributions(unittest.TestCase):
    def test_negative_and_interacting_topics(self):
        values = np.zeros(16)
        for mask in range(16):
            values[mask] = (
                10.0 - 3.0 * bool(mask & 1) + bool(mask & 2) - 2.0 * ((mask & 12) == 12)
            )
        response = audit._contributions(values)
        np.testing.assert_allclose(response["mean_marginal_reduction"], [3, -1, 1, 1])
        self.assertEqual(response["monotone_orders"], 0)
        self.assertEqual(response["better_on_addition"], [24, 0, 12, 12])
        self.assertEqual(response["worse_on_addition"], [0, 24, 0, 0])

    def test_synthetic_end_to_end(self):
        result = audit.evaluate(*fixture())
        self.assertEqual(result["parity"]["exact_builds"], 6)
        self.assertEqual(result["parity"]["cold_reads"], 164)
        self.assertEqual(result["parity"]["incremental_reads"], 70)
        for stage in result["parity"]["stages"]:
            self.assertEqual(stage["restart_reads"], 20)
            self.assertEqual(
                stage["stream_bytes"] - stage["memory_bytes"], 33 + 32 * stage["pairs"]
            )
        for part in ("cal", "verify"):
            diagnostic = result["channel_diagnostics"][part]
            self.assertEqual(diagnostic["sustain"]["count"], 8)
            errors = diagnostic["withdraw"]["errors"]
            self.assertEqual(errors["route"], errors["corrected"])
        for part in audit.HELD:
            self.assertEqual(result[part]["subsets"], 16)
            self.assertEqual(result[part]["orders"], 24)
            self.assertEqual(
                sum(result[part][k] for k in ("helped", "harmed", "unchanged")),
                result[part]["pairs"],
            )

    def test_published_accounting_without_private_traces(self):
        folder = Path(__file__).with_name("mesh_evidence")

        def read(name):
            return json.loads((folder / name).read_text(encoding="utf-8"))

        primary = read("retention.json")["records"]
        extra = read("retention_audit.json")
        for seed, ref, report in zip(capture.SEEDS, primary, extra, strict=True):
            self.assertEqual((ref["seed"], ref["mesh_sha"]), (seed, report["mesh_sha"]))
            self.assertEqual(report["seed"], seed)
            stages = report["parity"]["stages"]
            self.assertEqual([s["pairs"] for s in stages], [2, 4, 6, 8, 6, 8])
            for full, live in zip(ref["stages"], stages[:4], strict=True):
                for key in (
                    "pairs",
                    "prediction_sha",
                    "reader_sha",
                    "correction_passed",
                ):
                    self.assertEqual(full[key], live[key])
                overhead = live["stream_bytes"] - full["checkpoint_bytes"]
                self.assertEqual(overhead, 33 + 32 * live["pairs"])
            for part in audit.HELD:
                stats = report[part]
                methods = ref[part]["methods"]
                before = methods["prior"]["effect_error"]
                after = methods["retained"]["effect_error"]
                self.assertAlmostEqual(stats["prior_error"], before)
                self.assertAlmostEqual(stats["full_error"], after)
                self.assertAlmostEqual(
                    sum(stats["mean_marginal_reduction"]), before**2 - after**2
                )
                self.assertEqual(
                    sum(stats[k] for k in ("helped", "harmed", "unchanged")),
                    ref["admissions"][part]["count"],
                )

    @unittest.skipUnless(
        os.environ.get("HKB_RETENTION_TRACES"), "optional HKB-13 physical audit"
    )
    def test_archived_stream_parity(self):
        folder = Path(__file__).with_name("mesh_evidence")
        traces = Path(os.environ["HKB_RETENTION_TRACES"])
        primary = json.loads((folder / "retention.json").read_text(encoding="utf-8"))[
            "records"
        ]
        for seed, ref in zip(capture.SEEDS, primary, strict=True):
            result = audit.evaluate(*capture.load(traces / f"mesh-{seed}.npz"))
            self.assertEqual(result["mesh_sha"], ref["mesh_sha"])
            for part in audit.HELD:
                for key, method in (
                    ("prior_error", "prior"),
                    ("full_error", "retained"),
                ):
                    self.assertAlmostEqual(
                        result[part][key], ref[part]["methods"][method]["effect_error"]
                    )
            for stage, actual in zip(
                ref["stages"], result["parity"]["stages"][:4], strict=True
            ):
                self.assertEqual(
                    stage["correction_passed"], actual["correction_passed"]
                )
            self.assertLess(
                result["parity"]["incremental_reads"], result["parity"]["cold_reads"]
            )


if __name__ == "__main__":
    unittest.main()
