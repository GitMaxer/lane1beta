"""Small algebra, control and inventory tests. No assets, weights or checkpoints."""
from collections import Counter
import unittest

import numpy as np
import torch

import cohort
import design
from binding import EventBinding, phase_mask, retry
from prompts import parse


class TestEventBinding(unittest.TestCase):
    def setUp(self):
        self.x = torch.linspace(-1, 1, 516)
        self.key = np.eye(1, 64, 5)[0]

    def test_self_adjoint_involution_and_no_extra_energy(self):
        y = torch.randn(516, generator=torch.Generator().manual_seed(941))
        for mode in ("bound", "phase", "unbound"):
            b = EventBinding(self.key, mode)
            for i in range(5):
                b.begin()
                z = b.apply(self.x)
                self.assertTrue(torch.equal(z[-4:], self.x[-4:]))
                self.assertTrue(torch.equal(z, self.x) == (i == 0 or mode == "unbound"))
                self.assertTrue(torch.equal(self.x, b.apply(z)))
                self.assertTrue(torch.equal(z @ y, self.x @ b.apply(y)))
                self.assertEqual(float(self.x.norm()), float(z.norm()))
                self.assertFalse(b.apply(torch.zeros_like(self.x)).count_nonzero())
                b.finish(True)

    def test_shared_coordinates_only_after_onset(self):
        for k in range(3):
            full = phase_mask(self.key, k, "onset")
            shared = phase_mask(self.key, k, "shared")
            self.assertTrue(torch.equal(full[-4:], shared[-4:]))
            if k == 0:
                self.assertTrue(torch.equal(full, shared))
                self.assertTrue((full < 0).any())
            else:
                self.assertTrue((shared[:512:4] == 1).all())
                self.assertTrue(torch.equal(shared[:512].view(-1, 4)[:, 1:],
                                            full[:512].view(-1, 4)[:, 1:]))
            for mode in ("onset", "shared"):
                self.assertIsNone(phase_mask(None, k, mode))

    def test_contrast_preserves_adjoint_zero_and_phase_cardinality(self):
        y = torch.randn(516, generator=torch.Generator().manual_seed(4813))
        b = EventBinding(self.key, "contrast")
        for k in range(5):
            b.begin()
            self.assertTrue((b.mask[:512].reshape(4,128).mean(1) == (-.25 if k == 0 else .25)).all())
            self.assertTrue((b.mask[-4:] == 1).all())
            self.assertFalse(torch.equal(b.mask, phase_mask(np.roll(self.key, 2), k, "contrast")))
            self.assertTrue(torch.equal(self.x, b.apply(b.apply(self.x))))
            self.assertTrue(torch.equal(b.apply(self.x) @ y, self.x @ b.apply(y)))
            self.assertFalse(b.apply(torch.zeros_like(y)).count_nonzero())
            self.assertIsNone(phase_mask(None, k, "contrast"))
            b.finish(k < 4)
        b.begin()
        self.assertIsNone(b.mask)
        self.assertIs(b.apply(y), y)
        b.finish(True)

    def test_legacy_masks_survive_change_in_sorting_order(self):
        planes = np.random.default_rng(339).standard_normal((512, 64))
        for k in (0, 1, 2, 513):
            key = np.random.default_rng(k).standard_normal(64)
            key /= np.linalg.norm(key)
            old = np.roll(np.where(planes @ key >= 0, 1., -1.), 73*k)
            np.testing.assert_array_equal(old, phase_mask(key, k, "onset")[:512].numpy())

    def test_missing_event_breaks_chain(self):
        for gap in (0, 1):
            b = EventBinding(self.key, "bound")
            for step in range(4):
                b.begin()
                self.assertEqual(b.phase, min(step, gap))
                if step > gap:
                    self.assertIsNone(b.mask)
                b.apply(self.x)
                b.finish(step != gap)

    def test_duplicate_or_expired(self):
        b = EventBinding(self.key, "bound")
        with self.assertRaises(RuntimeError):
            b.apply(self.x)
        b.begin()
        with self.assertRaises(RuntimeError):
            b.begin()
        with self.assertRaises(RuntimeError):
            b.finish(True)
        b.apply(self.x)
        b.finish(True)
        with self.assertRaises(RuntimeError):
            b.finish(True)
        with self.assertRaises(RuntimeError):
            b.apply(self.x)

    def test_source_and_phase_controls(self):
        rng = torch.get_rng_state().clone()
        other = np.roll(self.key, 7)
        for k in (1, 2):
            self.assertIsNone(phase_mask(None, k, "bound"))
            self.assertIsNone(phase_mask(self.key, k, "unbound"))
            self.assertTrue(torch.equal(phase_mask(self.key, k, "phase"), phase_mask(other, k, "phase")))
            self.assertFalse(torch.equal(phase_mask(self.key, k, "bound"), phase_mask(other, k, "bound")))
        self.assertFalse(torch.equal(phase_mask(self.key, 1, "bound"), phase_mask(self.key, 2, "bound")))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_malformed_inputs(self):
        for x in (np.zeros(64), np.full(64, np.nan), np.ones(512), np.eye(64)):
            with self.assertRaises(ValueError):
                EventBinding(x, "bound")
        for phase in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                phase_mask(self.key, phase, "bound")
        b = EventBinding(self.key, "bound")
        b.begin()
        for vec in (self.x.double(), self.x[:-1], self.x*float("inf")):
            with self.assertRaises(ValueError):
                b.apply(vec)

    def test_matched_retry(self):
        u = torch.eye(64)[11]
        x, a = retry(u, self.key, "source")
        y, b = retry(u, self.key, "sham")
        self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(a, .35, places=6)
        self.assertAlmostEqual(float(y.norm()), 1., places=6)
        self.assertGreater(float(x[5]), .3)
        self.assertAlmostEqual(float(y[5]), 0., places=6)
        self.assertIs(retry(u, None, "source")[0], u)
        self.assertIs(retry(u, self.key, "ordinary")[0], u)
        self.assertIs(retry(u, u.numpy(), "source")[0], u)
        self.assertEqual(retry(u*0, self.key, "source")[1], 0.)

    def test_frozen_crossover(self):
        self.assertTrue(set(cohort.WORDS).isdisjoint(cohort.vocabulary(4721)))
        for seed, first in cohort.FIRST.items():
            for flip in (0, 1):
                teach = [t for w in range(1, 13) for t in cohort.lessons(seed, w, flip)]
                held = cohort.held(seed, False, flip)
                self.assertEqual(len(set(t.prompt for t in held)), 16)
                self.assertEqual(len(teach), 48)
                self.assertEqual(Counter(t.answer[0] for t in teach), {w: 12 for w in cohort.vocabulary(seed)})
                self.assertEqual(sum(len(t.answer)+1 for t in teach), 120)
                self.assertFalse({t.prompt for t in teach} & {t.prompt for t in held})
                for t in teach + held:
                    self.assertEqual(len(parse(t.prompt)), 1)
                    self.assertFalse(any(w in t.prompt for w in cohort.vocabulary(seed)))
                for i, t in enumerate(teach):
                    self.assertIn(design.PEOPLE[first ^ int(i >= 24)], t.prompt)
                for a, b in zip(held, cohort.held(seed, False, 1-flip), strict=True):
                    self.assertEqual((a.prompt, a.answer[0]), (b.prompt, b.answer[0]))
                    self.assertEqual({len(a.answer), len(b.answer)}, {1, 2})


if __name__ == "__main__":
    unittest.main()
