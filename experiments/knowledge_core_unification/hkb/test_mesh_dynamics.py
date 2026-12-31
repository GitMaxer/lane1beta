"""HKB-07. Small analytic panels and replay of the actual measured trajectories."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

import numpy as np

from experiments.knowledge_core_unification.hkb.mesh_dynamics import (
    HISTORY, compress, fit_step, train, relative,
)
from experiments.knowledge_core_unification.hkb.mesh_memory import MeshMemory, Witness
from experiments.knowledge_core_unification.hkb.mesh_capture import SEEDS, CUT, read, verify
from experiments.knowledge_core_unification.hkb.mesh_benchmark import _rows, evaluate


def examples(owner="lab", width=256, context="a", slope=.8):
    rng = np.random.default_rng(11621)
    out = []
    for i in range(20):
        part = "fit" if i < 12 else "cal"
        x, y = rng.normal(size=(2, width))
        z = np.stack((x, y, slope*y+.05, slope**2*y-.02))
        out.append(Witness.measured(owner, context, f"s{i}", f"{part}-{i//2}", part, 3, z))
    return tuple(out)


class GainTests(unittest.TestCase):
    def test_saturated_gain_and_flat_reference(self):
        rng = np.random.default_rng(11633)
        x = rng.normal(size=(12, 256))
        y = 6*x+np.roll(x, 3, axis=1)
        raw = fit_step(x, y, bounded=False)
        clipped = fit_step(x, y)
        self.assertGreater(raw.gain, 5.)
        self.assertEqual(clipped.gain, 1.)
        eye = np.eye(256)
        dense = raw.apply(eye) - raw.apply(np.zeros(256))
        u, s, vt = np.linalg.svd(dense, full_matrices=False)
        expected = (u*np.minimum(s, 1.))@vt
        np.testing.assert_allclose(clipped.apply(eye)-clipped.apply(np.zeros(256)),
                                   expected, atol=1e-10)
        np.testing.assert_allclose(clipped.apply(x.mean(0)), y.mean(0), atol=1e-10)

    def test_off_span_and_zero_rank(self):
        rng = np.random.default_rng(11657)
        x = np.zeros((10, 512))
        x[:, :3] = rng.normal(size=(10, 3))
        v = np.eye(512)[100]
        f = fit_step(x, -.75*x+.1)
        np.testing.assert_allclose(f.apply(v), -.75*v+.1, atol=1e-10)
        flat = fit_step(x*0, x*0+.25)
        self.assertEqual(flat.rank, 0)
        np.testing.assert_allclose(flat.apply(v), .25)

    def test_recursive_nonexpansion(self):
        rng = np.random.default_rng(11677)
        z = rng.normal(size=(18, 8, 128))*np.arange(1, 9)[None, :, None]
        p = z[:3, :2]
        delta = rng.normal(size=p.shape)*.001
        for alpha in HISTORY:
            path = train(z, alpha)
            width = np.linalg.norm(delta, axis=-1).max(axis=1)
            change = np.linalg.norm(path.predict(p+delta)-path.predict(p), axis=-1)
            self.assertTrue(np.all(change <= width[:, None]+1e-9))
            self.assertEqual(len(path.digest), 64)
            with self.assertRaises(ValueError):
                path.predict(z)

    def test_rms_amplification_and_all_prefixes(self):
        rng = np.random.default_rng(11663)
        a = rng.normal(size=(10, 128))
        z = np.stack((a, a, .25*a, 2.5*a, 4*a), axis=1)
        for alpha in HISTORY:
            path = train(z, alpha, rms=True)
            gains = np.array(path.sensitivity())
            self.assertTrue(any(step.gain > 1 for step in path.steps))
            self.assertTrue(all(step.gain <= 2 for step in path.steps))
            self.assertTrue(np.all(np.cumsum(gains**2) <= np.arange(1,4)+1e-10))
            noise = rng.normal(size=(1, 2, 128))*.01
            delta = path.predict(z[:1, :2]+noise)-path.predict(z[:1, :2])
            bound = np.max(np.sum(noise**2, axis=-1))*np.arange(1, 4)
            self.assertTrue(np.all(np.cumsum(np.sum(delta**2, axis=-1)) <= bound+1e-10))
        with self.assertRaises(ValueError):
            train(z, bounded=False, rms=True)

    def test_compression_bound_and_means(self):
        rng = np.random.default_rng(11667)
        z = rng.normal(size=(10, 6, 128))
        path = train(z, .25, rms=True)
        for n in (0, 1, 4):
            packed = compress(path, z, n)
            self.assertLess(len(packed.packed()), len(path.packed()))
            np.testing.assert_allclose(packed.predict(z[:, :2]).mean(0), z[:, 2:].mean(0),
                                       rtol=0., atol=1e-10)
            for step in packed.steps:
                a = step.apply(np.eye(128))-step.apply(np.zeros(128))
                self.assertLessEqual(np.linalg.norm(a, 2), step.gain+1e-10)

    def test_bad_numeric_inputs(self):
        z = np.ones((5, 256))
        for bad in (z[:1], z[:,:100], z*np.nan, z*1e10, z.astype(bool)):
            with self.assertRaises(ValueError):
                fit_step(bad, bad)
        self.assertIsNone(relative(z, z*0))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.rows = examples()
        self.m = MeshMemory("lab", 256, 3, 2)
        self.g = self.m.revise(self.rows, expected=self.m.generation)
        self.prefix = np.random.default_rng(121).normal(size=(2, 256))

    def test_incremental_acquisition_retraction_and_no_feedback(self):
        old = self.m.channel("a")
        f = self.m.predict("lab", "a", 3, self.prefix, expected=self.g)
        self.assertEqual(f.status, "inferred")
        self.assertIsNone(f.factual_authority)
        self.assertFalse(f.execution_permitted)
        np.testing.assert_allclose(f.frames[0], .8*self.prefix[1]+.05, atol=1e-9)
        with self.assertRaises(ValueError):
            self.m.revise((f,), expected=self.g)
        self.assertEqual(self.g, self.m.revise(self.rows, expected=self.g))
        second = examples(context="b", slope=-.7)
        g1 = self.m.revise(second, expected=self.g)
        self.assertIs(self.m.channel("a"), old)
        self.assertEqual(self.m.predict("lab", "a", 3, self.prefix, expected=self.g).status, "stale")
        g2 = self.m.revise(revoke=self.m.receipts("b"), expected=g1)
        self.assertEqual(self.m.predict("lab", "b", 3, self.prefix, expected=g2).status,
                         "unknown_context")
        self.assertIs(self.m.channel("a"), old)
        self.assertEqual(self.m.predict("lab", "a", 3, self.prefix, expected=g2).frames, f.frames)
        self.assertEqual(len({self.g, g1, g2}), 3)

    def test_correction_in_place_needs_receipts(self):
        different = examples(slope=-.7)
        with self.assertRaises(ValueError):
            self.m.revise(different, expected=self.g)
        pins = self.m.receipts("a")
        g1 = self.m.revise(different, revoke=pins, expected=self.g)
        self.assertNotEqual(g1, self.g)
        y = self.m.predict("lab", "a", 3, self.prefix, expected=g1)
        np.testing.assert_allclose(y.frames[0], -.7*self.prefix[1]+.05, atol=1e-9)
        with self.assertRaises(ValueError):
            self.m.revise(revoke=pins, expected=g1)
        self.assertEqual(g1, self.m.generation)

    def test_scope_and_partition_integrity(self):
        for r in (replace(self.rows[0], owner="other"), replace(self.rows[0], cut=4),
                  replace(self.rows[0], source="unseen", group=self.rows[-1].group),
                  replace(self.rows[0], context="another", partition="cal", group="cal-9"),
                  replace(self.rows[0], partition="test"), replace(self.rows[0], values=b"")):
            with self.assertRaises(ValueError):
                self.m.revise((r,), expected=self.g)
        for owner, cut in (("else", 3), ("lab", 2)):
            out = self.m.predict(owner, "a", cut, self.prefix, expected=self.g)
            self.assertEqual(out.status, "wrong_scope")
        self.assertEqual(self.g, self.m.generation)
        with self.assertRaises(ValueError):
            self.m.predict("lab", "a", 3, np.ones((3,256)), expected=self.g)

    def test_disputed_and_silent_channels_refuse(self):
        b = list(examples(context="b"))
        b[-1] = replace(b[-1], values=b[0].values)
        g = self.m.revise(tuple(b), expected=self.g)
        self.assertEqual(self.m.channel("b").status, "trajectory_overlap")
        mute = tuple(replace(x, values=bytes(len(x.values))) if x.partition=="cal" else x
                     for x in examples(context="silent"))
        g = self.m.revise(mute, expected=g)
        self.assertEqual(self.m.channel("silent").status, "silent_calibration")
        self.assertFalse(self.m.predict("lab", "silent", 3, self.prefix, expected=g).frames)

    def test_invalidated_channel_integrity(self):
        ch = self.m.channel("a")
        self.m._channels["a"] = replace(ch, path=replace(ch.path, history=1.))
        self.assertEqual(self.m.predict("lab", "a", 3, self.prefix, expected=self.g).status,
                         "stale")


class PhysicalReplayTests(unittest.TestCase):
    def test_aggregate_accounting(self):
        root = Path(__file__).with_name("mesh_evidence")
        report = json.loads((root/"results.json").read_text(encoding="utf-8"))
        self.assertEqual([r["seed"] for r in report["runs"]], list(SEEDS))
        for r in report["runs"]:
            self.assertEqual(sum(p["rows"] for p in r["partitions"].values())*8, r["ticks"])
            self.assertTrue(r["rollback"])
            if "refusal" in r:
                continue
            for key in ("gated_pairs", "rms_gated_pairs"):
                self.assertEqual(sum(r[key].values()), r["partitions"]["test"]["rows"]//2)
            for c in r["rms"]:
                self.assertTrue(np.all(np.cumsum(np.square(c["sensitivity"])) <= np.arange(1,6)+1e-8))
            best = r["scores"][r["best_control"]]["roll"]
            self.assertEqual(r["achieved_margin"], r["physically_disjoint"] and r["scores"]["bounded"]["roll"] < .95*best)

    @unittest.skipUnless(os.environ.get("HKB_MESH_TRACES"), "optional local native measurements")
    def test_verified_captures_and_prefix_ownership(self):
        root = Path(__file__).with_name("mesh_evidence")
        report = json.loads((root/"results.json").read_text(encoding="utf-8"))
        self.assertEqual([r["seed"] for r in report["runs"]], list(SEEDS))
        first = None
        for run in report["runs"]:
            path = Path(os.environ["HKB_MESH_TRACES"])/f"mesh-{run['seed']}.npz"
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), run["file_sha"])
            z, meta = read(path)
            self.assertEqual(meta["ticks"], 512)
            self.assertEqual(meta["mesh_sha"], run["mesh_sha"])
            a, paths = evaluate(z, meta, first)
            if first is None:
                first = paths
            self.assertEqual(a["status"], run["status"])
            self.assertEqual(a["partitions"]["test"]["seen_in_previous"], 0)
            self.assertEqual(a["partitions"]["test"]["repeated_prefixes"], 0)
            self.assertEqual(a["rms_gated_pairs"], run["rms_gated_pairs"])
            self.assertEqual(a["gated_pairs"], run["gated_pairs"])
            for key, values in a.get("scores", {}).items():
                self.assertAlmostEqual(values["roll"], run["scores"][key]["roll"], places=7)
            # Changing future test readings cannot change any captured training row.
            shadow = z.copy()
            shadow[-16:, CUT:] += .001
            self.assertEqual(_rows(z, meta), _rows(shadow, meta))
            with self.assertRaises(ValueError):
                verify(shadow, meta)
            with self.assertRaises(ValueError):
                verify(z, {**meta, "rollback_exact": False})
