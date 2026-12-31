"""Interventions and refusal controls on the single-owner continuous relation path."""
import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream
from experiments.knowledge_core_unification.hkb.bound_world import HOME, read_packet, record
from experiments.knowledge_core_unification.hkb.contract import decode, encode
from experiments.knowledge_core_unification.hkb.experience_transport import ExperienceTransport
from experiments.knowledge_core_unification.hkb.isometry import fit
from experiments.knowledge_core_unification.hkb.transport_benchmark import intervention
from experiments.knowledge_core_unification.hkb.transport_core import cohort
from experiments.knowledge_core_unification.hkb.transport_world import World, prediction, PATHS, samples


class MotionTests(unittest.TestCase):
    def test_composition_compression_and_inverse(self):
        w = World(10903, 2, .15)
        for width in (256, 512):
            m = w.acquire(width)
            self.assertFalse(m.denied)
            for link in m.links:
                self.assertEqual(link.move.retained, 34)
                self.assertEqual(len(link.move.factors), 2*16*12*8)
                self.assertEqual(len(m.receipts(link.predicate)), 112)
            for path in PATHS:
                for inv in (False, True):
                    f = m.read(w.queries[0], tuple(path), inverse=inv)
                    self.assertFalse(f.execution_permitted)
                    self.assertEqual(f.facts.evidence.status, "observed")
                    self.assertEqual(f.inferred_mask, f.facts.micro_mask)
                    np.testing.assert_allclose(prediction(f), w.truth(w.inputs[0], path, inverse=inv),
                                               atol=1e-10, rtol=0.)

    def test_recurrent_update_and_negative_controls(self):
        result = intervention(10909, 256)
        self.assertEqual(len(set(result["generations"])), 3)
        self.assertGreater(result["frozen_old_error"], .01)

    def test_reject_unsupported_context_radius_layout_and_predicate(self):
        w = World(10913, 1)
        p = ("a", "b")
        record(w.body, "other", "held-0", w.field(w.inputs[0]), place=("lab", "other", 7))
        m = w.acquire(256)
        self.assertEqual(m.read(read_packet("held-0", place=("lab", "other", 7)), p).status,
                         "wrong_context")
        self.assertEqual(m.read(w.queries[0], ("b", "c")).failed_step, 2)
        for invalid in [(), "ab", ("a",)*5]:
            with self.assertRaises(ValueError):
                m.read(w.queries[0], invalid)
        record(w.body, "large", "extra", w.field(2*w.inputs[0]))
        self.assertEqual(m.refresh().read(read_packet("extra"), p).status, "unsupported")
        record(w.body, "partial", "chart", {8: (.2, .4, .4)})
        self.assertEqual(m.refresh().read(read_packet("chart"), p).status, "layout_mismatch")

    def test_disjoint_support_and_validation(self):
        w = World(10921, 1)
        record(w.body, "same", "extra", w.field(w.inputs[0]), groups=("initial-fit-left", "new"))
        record(w.body, "entity", "example-x-0", w.field(w.inputs[0]))
        m = w.acquire(256)
        self.assertEqual(m.read(read_packet("extra"), ("a",)).status, "group_overlap")
        self.assertEqual(m.read(read_packet("example-x-0"), ("a",)).status, "entity_overlap")
        a = decode(next(w.packets("a", "a", "overlap")))
        a.update(group="initial-validate-left", event="initial-a-0")
        w.body.write(encode(a))
        with self.assertRaisesRegex(ValueError, "overlaps validation"):
            m.refresh()

    def test_corrupt_factors_and_pages_do_not_fall_back_to_facts(self):
        w = World(10937, 1)
        m = w.acquire(256)
        a, b = m.links
        move = replace(a.move, factors=bytes(len(a.move.factors)))
        broken = replace(m, links=(replace(a, move=move), b))
        self.assertFalse(broken.current())
        # Recomputing a digest is not a trusted acquisition, even when
        # replayed on unchanged observed endpoints.
        forged = replace(broken, generation=broken._digest())
        self.assertFalse(forged.current())
        with self.assertRaises(ValueError):
            forged.refresh()
        self.assertEqual(forged.read(w.queries[0], ("a",)).status, "stale")
        with self.assertRaises(ValueError):
            broken.refresh()
        self.assertFalse(replace(m, location=("lab", "other", 7)).current())
        bad = replace(m, memory=replace(m.memory, pages=()))
        for bank in (bad, broken):
            f = bank.read(w.queries[0], ("a",))
            self.assertEqual(f.facts.evidence.status, "observed")
            self.assertFalse(f.inferred)
            self.assertEqual(f.status, "stale")

    def test_incomplete_validation_nonisometry_and_permutation_null(self):
        rng = np.random.default_rng(10939)
        x = np.pad(samples(rng, 56), ((0, 0), (0, 244)))
        y = x[:, ::-1]
        op = fit(x[:40], y[:40], x[40:], y[40:])
        z = np.zeros(256)
        z[25] = .05
        self.assertIsNone(op.apply(z))
        with self.assertRaisesRegex(ValueError, "validation span"):
            fit(x[:40], y[:40], x[40:48], y[40:48])
        for bad in (y[:40]*.9, np.roll(y[:40], 1, axis=0)):
            with self.assertRaises(ValueError):
                fit(x[:40], bad, x[40:], y[40:])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            fit(x[:40], y[:40], x[40:], np.roll(y[40:], 1, axis=0))

    def test_common_experience_and_live_revocation(self):
        w = World(10949, 1)
        core = ExperienceCore(w.body, "transport-chart", scope=HOME[0])
        stream = Stream(10949)
        stream.context = HOME[1]
        view = stream.samples(0, 1)[0].point
        q, path = w.queries[0], ("a", "b")
        reader = ExperienceTransport(core, HOME, ("a", "b"))
        self.assertEqual(reader.read(q, view, path).status, "unknown")

        batches = cohort(stream, 0, 72), cohort(stream, 0, 32), cohort(stream, 4, 48)
        core.acquire(HOME[1], stream.sensor, *batches, expected_digest=core.digest())
        f = reader.read(q, view, path)
        self.assertEqual(f.status, "inferred")
        self.assertFalse(decode(f.wire())["execution_permitted"])
        facts = decode(f.trajectory)["facts"]
        self.assertTrue(int(facts.pop("unknown_micro_mask"), 16))
        self.assertEqual(facts, decode(f.navigation)["read"]["facts"])
        restored = ExperienceCore.restore(core.snapshot())
        self.assertEqual(ExperienceTransport(restored, HOME, ("a", "b")).read(q, view, path), f)
        core.revise(revocations=(w.pins["a"][0],), expected_digest=core.digest())
        self.assertEqual(reader.read(q, view, path).status, "unqualified_relation")
        self.assertEqual(reader.read(q, view, ("b",)).status, "inferred")
        _, body = core.views()
        from experiments.knowledge_core_unification.hkb.body import _receipt
        pin = _receipt(body._active[decode(batches[0][0].packet)["source"]][0])
        core.revise(revocations=(pin,), expected_digest=core.digest())
        stale = reader.read(q, view, ("b",))
        self.assertEqual(stale.status, "stale_navigation")
        self.assertIsNone(stale.trajectory)
