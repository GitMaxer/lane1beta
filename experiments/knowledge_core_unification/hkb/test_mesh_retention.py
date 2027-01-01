"""HKB-13 invariants. Procedural fixtures do not measure physical performance."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_admission as a
from experiments.knowledge_core_unification.hkb import mesh_retention as r
from experiments.knowledge_core_unification.hkb import mesh_retention_benchmark as b
from experiments.knowledge_core_unification.hkb import mesh_retention_capture as c
from experiments.knowledge_core_unification.hkb import mesh_routing_capture as previous
from experiments.knowledge_core_unification.hkb.test_mesh_accumulation import support
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    ADO,
    HIGH,
    LOW,
    STOP,
    panel,
)
from experiments.knowledge_core_unification.hkb.test_mesh_error import build
from experiments.knowledge_core_unification.hkb.test_mesh_selectivity import (
    _fixture,
    tuning,
)


def verify_rows():
    return tuple(replace(w, partition="verify") for w in support(40, 8))


def fixture():
    data, meta = _fixture()
    extra = verify_rows()
    meta["witnesses"].extend(
        {
            "topic": w.group,
            "prompt_sha": w.source,
            "partition": w.partition,
            "mode": w.context,
            "spikes": [0] * 8,
        }
        for w in extra
    )
    data = np.concatenate(
        (data, np.stack([np.vstack((w.array()[0], w.array())) for w in extra]))
    )
    meta["ticks"] = len(data) * 8
    return data, meta


class Geometry(unittest.TestCase):
    def test_exact_sites_background_compactness_and_extreme_distances(self):
        for n in (1, 8, 64):
            rng = np.random.default_rng(501 + n)
            sites = rng.normal(size=(n, 4))
            d = np.linalg.norm(sites[:, None] - sites[None], axis=-1)
            np.testing.assert_array_equal(r._weights(d), np.eye(n))
        d = np.array(
            [[1e-250, 1.0, 2.0, 3.0], [1e40, 3.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0]]
        )
        w = r._weights(d)
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue((w >= 0).all() and (w.sum(1) <= 1.0 + 1e-12).all())
        self.assertEqual(w[0, 0], 1.0)
        self.assertFalse(w[1].any())
        np.testing.assert_allclose(w[2], np.full(4, 1 / 12))
        for bad in ([0.0, 0.0], [-1.0, 1.0], [np.nan, 1.0], [1.0, np.inf]):
            with self.assertRaises(ValueError):
                r._weights(np.array([bad]))

    def test_order_and_far_insertions_do_not_disturb_prior_sites(self):
        d = np.array([[0.25, 0.4, 0.0], [0.2, 0.3, 0.4]])
        w = r._weights(d)
        np.testing.assert_array_equal(w[:, ::-1], r._weights(d[:, ::-1]))
        np.testing.assert_array_equal(
            w, r._weights(np.column_stack((d, [2.0, 3.0])))[:, :3]
        )
        self.assertEqual(w[0, 2], 1.0)

    def test_rank_bound_and_silence(self):
        rng = np.random.default_rng(101)
        k = rng.normal(size=(12, 64))
        base = rng.normal(size=(12, 2, 5, 256))
        target = rng.normal(size=(12, 5, 256))
        prior = r._Prior.fit(k, base, target)
        self.assertEqual(prior.basis.shape, (4, 1280))
        extrapolated = prior.code(k * 1e4, base * 1e4) @ prior.basis
        self.assertLessEqual(
            np.linalg.norm(extrapolated, axis=1).max(), prior.bound + 1e-10
        )
        silent = r._Prior.fit(k * 0, base * 0, target * 0)
        self.assertFalse(silent.code(k, base).any())

    def test_margin_and_cost(self):
        eight = ("stop", 8, (0.5, 0.9, 0.4))
        twelve = ("global", 12, (0.5, 0.86, 0.75))
        sixteen = ("variance", 16, (0.5, 0.858, 0.7))
        self.assertEqual(min((eight, twelve, sixteen), key=a._cost), twelve)
        self.assertTrue(a._cost(("stop", 8, (0.95, 0.3, 0.2)))[0])
        self.assertTrue(a._cost(("stop", 8, (None, 0.3, 0.2)))[0])
        self.assertFalse(a._cost(("variance", 16, (0.949, 0.8, 0.9)))[0])


class Admission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.old = build(panel())
        cls.verification = verify_rows()
        cls.reader = cls.make(cls.verification)
        cls.rows = support(0, 8)
        cls.tune = tuning()
        cls.z = support(50, 1)[0].array()[:2]

    @classmethod
    def make(cls, rows):
        return a.verified_reader(cls.base, "lab", 3, rows, expected=cls.base.generation)

    @classmethod
    def model(cls, reader):
        m = r.AccumulatingMemory(reader)
        g = m.revise(cls.rows, expected=m.generation)
        return r.RetainedReader(m, cls.rows, cls.tune, cls.verification, expected=g)

    def test_verification_cannot_choose_route_or_mutate_default_reader(self):
        changed = []
        for w in self.verification:
            x = w.array().copy()
            x[2:] *= -90
            changed.append(replace(w, values=x.tobytes()))
        other = self.make(tuple(changed))
        self.assertEqual(
            b._profile(self.reader)["comparisons"], b._profile(other)["comparisons"]
        )
        self.assertEqual(self.reader._profile.action, other._profile.action)
        self.assertEqual(self.reader._profile.blocks, other._profile.blocks)
        self.assertNotEqual(self.reader._evidence, other._evidence)
        self.assertNotEqual(
            b._profile(self.reader)["verify"], b._profile(other)["verify"]
        )
        self.assertTrue(self.old.current())
        self.assertIsNone(self.old._profile)
        with self.assertRaisesRegex(ValueError, "verification evidence"):
            self.model(other)

    def test_independent_panel_excludes_aliases_and_cross_owner(self):
        v = self.verification
        for bad in (v[:-4], v[:2] + v[:-2], (replace(v[0], owner="other"),) + v[1:]):
            with self.assertRaises(ValueError):
                a._verification(self.reader, bad)
        forged = tuple(
            replace(w, partition="verify", group=v[0].group, source="other")
            for w in panel()[:2]
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            a._verification(self.reader, forged + v[2:])
        memory = r.AccumulatingMemory(self.reader)
        for part in ("support", "tune"):
            forged = tuple(
                replace(w, partition=part, group="new", source="new") for w in v[:2]
            )
            with self.assertRaisesRegex(ValueError, "verification overlap"):
                memory._measure(*forged, partition=part)

    def test_12_block_session_resumes_without_reopening_blocks(self):
        # Force selection, never qualification, to exercise the middle budget.
        with patch.object(a, "_cost", side_effect=lambda row: (row[1] != 12, row[0])):
            reader = self.make(self.verification)
        self.assertEqual(reader._profile.blocks, 12)
        s = reader.capture("lab", 3, self.z, "query", expected=reader._generation)
        low = s.advance(LOW, expected_pin=s.pin)
        self.assertEqual(low.status, "pending")
        self.assertEqual(low, s.advance(ADO, expected_pin=s.pin))
        self.assertEqual(len(low.measured), 8)
        self.assertFalse(low.forecasts)
        ready = s.advance(HIGH, expected_pin=s.pin)
        self.assertEqual(len({i for i, _ in ready.measured}), 12)
        self.assertEqual(low.measured, ready.measured[:8])
        reader._profile = replace(reader._profile, blocks=8)
        self.assertFalse(reader.current())
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")

    def test_refusal_precedes_correction_and_revoke_invalidates_reads(self):
        model = self.model(self.reader)
        m = model._memory
        s = model.capture("lab", 3, self.z, "q", expected=model.generation)
        self.assertEqual(
            s.advance(HIGH, expected_pin="wrong").status, "wrong_observation"
        )
        self.assertEqual(s.advance(STOP, expected_pin=s.pin).status, "deferred")
        with patch.object(model, "_predict", side_effect=AssertionError("premature")):
            out = s.advance(HIGH, expected_pin=s.pin)
        self.assertEqual(out.status, "base_refusal")
        self.assertIsNone(out.proposal)
        m.revise(revoke=(m.receipts()[self.rows[0].source],), expected=m.generation)
        self.assertFalse(model.current())
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            model.capture("lab", 3, self.z, "q", expected=model.generation)

    def test_seal_covers_support_codes_and_prior(self):
        model = self.model(self.reader)
        m = model._memory
        bad = tuple(replace(w, group="other") for w in self.rows)
        with self.assertRaisesRegex(ValueError, "different support"):
            r.RetainedReader(
                m, bad, self.tune, self.verification, expected=m.generation
            )
        with self.assertRaises(ValueError):
            model._prior.projection[0, 0] = 1
        codes = model._codes
        model._codes = codes + 1
        self.assertFalse(model.current())
        model._codes = codes
        self.assertTrue(model.current())
        model._prior = replace(model._prior, bound=model._prior.bound + 1)
        self.assertFalse(model.current())

    def test_correction_gate_and_no_authority(self):
        reader = self.make(self.verification)
        reader._status = {k: "qualified" for k in r.MODES}
        reader._gates = {k: r.Gate(0.1, 1.0, 1.0) for k in reader._gates}
        reader._evidence = reader._derived_digest()
        model = self.model(reader)
        for ok in (False, True):
            model._checks = (r.Gate(0.2 if ok else 1.0, 1.0, 1.0),) * 2
            model._generation = model._seal()
            s = model.capture("lab", 3, self.z, "q", expected=model.generation)
            out = s.advance(HIGH, expected_pin=s.pin)
            self.assertTrue(b._admitted(out.base))
            if not ok:
                self.assertEqual(out.status, "correction_refusal")
                self.assertIsNone(out.proposal)
                continue
            self.assertEqual(out.status, "diagnostic")
            self.assertEqual(out.proposal.status, "unqualified")
            self.assertFalse(out.proposal.execution_permitted)
            self.assertIsNone(out.proposal.factual_authority)
            with self.assertRaises(ValueError):
                model._memory.revise(
                    (out.proposal, self.rows[1]), expected=model._memory.generation
                )


class Trial(unittest.TestCase):
    def test_fresh_frames_and_partitions(self):
        self.assertTrue(set(c.SEEDS).isdisjoint(previous.SEEDS))
        self.assertTrue(set(c.TEST).isdisjoint(previous.TEST))
        self.assertTrue(set(c.HELD).isdisjoint(previous.HELD))
        for seed in c.SEEDS:
            schedule = list(c.corpus(seed, replication=()))
            self.assertEqual(len(schedule), 72)
            self.assertEqual(len({t for _, _, t in schedule}), 72)
            names = {}
            for part, topic, _ in schedule:
                names.setdefault(part, []).append(topic)
            self.assertEqual(names.pop("revisit"), names["support"])
            self.assertEqual(
                sum(map(len, names.values())), 2 * len(set().union(*names.values()))
            )
            for topics in names.values():
                self.assertEqual(topics[::2], topics[1::2])

    def test_no_held_response_leak_and_exact_recall(self):
        data, meta = fixture()
        first = b.evaluate(data, meta)
        changed = data.copy()
        changed[-56:-16, 3:] *= -1
        second = b.evaluate(changed, meta)
        self.assertEqual(first["profile"], second["profile"])
        self.assertEqual(first["admissions"], second["admissions"])
        self.assertEqual(first["revision"]["stale_sessions"], 20)
        self.assertTrue(first["revision"]["restored_exact"])
        self.assertEqual(first["revision"]["removed_changed"], 2)
        self.assertLessEqual(first["revision"]["remaining_max_error"], 1e-9)
        self.assertEqual(first["retention"]["count"], 6)
        for h, x in zip(first["stages"], second["stages"], strict=True):
            for k in ("reader_sha", "prior_sha", "prediction_sha", "correction_gates"):
                self.assertEqual(h[k], x[k])
            self.assertLessEqual(h["support_error"], 1e-9)
        for p in b.HELD:
            self.assertNotEqual(first[p]["methods"], second[p]["methods"])
            self.assertIsNone(first[p]["admitted_scores"])

    def test_strict_verdict(self):
        stats = {"correct": 10, "roll": 0.2, "effect_error": 0.25}
        methods = {
            "hkb09": stats,
            "hkb12": stats,
            "retained": dict(stats, effect_error=0.22),
        }
        info = {
            "transfer": {"admitted": 10, "proposals": 10},
            "revisit": {"admitted": 7, "proposals": 7},
        }
        retention = {"original": stats, "immediate": stats, "final": stats}

        def verdict():
            return b._verdict(
                methods,
                info,
                retention,
                [{"support_error": 1e-12}],
                {"remaining_max_error": 0.0},
            )

        self.assertTrue(verdict()["usable_pass"])
        self.assertTrue(verdict()["effect_goal"])
        info["transfer"]["proposals"] = 0
        self.assertFalse(verdict()["usable_pass"])
        self.assertTrue(verdict()["pass"])
        retention["final"] = dict(stats, effect_error=0.263)
        self.assertFalse(verdict()["pass"])
        retention["final"] = stats
        info["transfer"]["admitted"] = 9
        self.assertFalse(verdict()["pass"])

    @unittest.skipUnless(
        os.environ.get("HKB_RETENTION_TRACES"), "optional HKB-13 physical replay"
    )
    def test_local_replay(self):
        folder = Path(__file__).with_name("mesh_evidence")
        report = json.loads((folder / "retention.json").read_text(encoding="utf-8"))
        root = Path(os.environ["HKB_RETENTION_TRACES"])
        for seed, ref in zip(c.SEEDS, report["records"], strict=True):
            actual = b.evaluate(*c.load(root / f"mesh-{seed}.npz"))
            for k in (
                "seed",
                "ticks",
                "mesh_sha",
                "checks",
                "admissions",
                "pass",
                "usable_pass",
                "effect_goal",
            ):
                self.assertEqual(actual[k], ref[k])
            for p in b.HELD:
                for name, stats in ref[p]["methods"].items():
                    for k in ("effect_error", "roll", "correct"):
                        self.assertAlmostEqual(stats[k], actual[p]["methods"][name][k])
            self.assertTrue(actual["revision"]["restored_exact"])
            self.assertEqual(actual["revision"]["stale_sessions"], 20)
            self.assertLessEqual(actual["revision"]["remaining_max_error"], 1e-9)


if __name__ == "__main__":
    unittest.main()
