"""Pure NumPy checks. Never fetch data, import torch or train an organism."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce.consequences.geometry import (
    CueMap,
    EffectMap,
    Evidence,
    GroundedRouter,
    changes,
    eligible,
    expand,
    scene,
)
from experiments.knowledge_core_unification.hmce.consequences.language import counts
from experiments.knowledge_core_unification.hmce.consequences.operators import (
    ActionSpace,
    Lesson,
    Observations,
    UnresolvedTransition,
    identify,
    synchronize,
)
from experiments.knowledge_core_unification.hmce.consequences.panels import (
    panels,
    words,
)
from experiments.knowledge_core_unification.hmce.consequences.simulation import (
    GRID,
    SPLITS,
    rotation,
    split,
    world,
)
from experiments.knowledge_core_unification.hmce.input_geometry.sensory import Stimulus
from experiments.knowledge_core_unification.hmce.schema import LABELS

I = np.eye(64)
EMPTY = I[:0]


def cue(*ids):
    return Stimulus(I[0], I[list(ids)], EMPTY)


class EffectTests(unittest.TestCase):
    def test_alignment_is_not_row_order(self):
        perm = np.random.default_rng(42).permutation(64)
        training = [cue(i) for i in perm]
        model = EffectMap.fit(I[::-1], np.arange(64)[::-1], training, I[perm])
        np.testing.assert_array_equal(model.scores(training).argmax(1), perm)
        flipped = EffectMap.fit(I, np.arange(64), training, np.roll(I[perm], 1, axis=0))
        np.testing.assert_array_equal(
            flipped.scores(training).argmax(1), np.roll(perm, 1)
        )
        self.assertFalse(model.language.weights.flags.writeable)
        with self.assertRaises(ValueError):
            model.reference.flags.writeable = True

    def test_shared_frame_unknown_and_repeats(self):
        m = CueMap.fit([cue(0, 1), cue(0, 2)], I[1:3])
        self.assertTrue(np.all(m.predict([cue(0), cue(4)]) == 0))
        np.testing.assert_allclose(m.predict([cue(0, 1, 1)]), m.predict([cue(1)]))
        self.assertFalse(eligible(m.predict([cue(1, 2)]))[0])

    def test_direction_and_cancellation(self):
        x = scene([cue(4, 8), cue(5, 8)])
        y = scene([cue(4, 7), cue(5, 7)])
        np.testing.assert_array_equal(changes(x, y), [I[7] - I[8]] * 2)
        np.testing.assert_array_equal(changes(y, x), -changes(x, y))

    def test_invalid_input_and_absence(self):
        with self.assertRaises(ValueError):
            EffectMap.fit(I, np.zeros(64, int), [cue(0), cue(1)], I[:2])
        with self.assertRaises(ValueError):
            EffectMap.fit(I, np.arange(64), [cue(0), cue(1)], I[:3])
        with self.assertRaises(ValueError):
            CueMap.fit([cue(0), cue(2)], np.full((2, 64), np.inf))
        self.assertEqual(
            counts(np.zeros((1, 64)), np.array([0])), {"n": 1, "top1": 0, "top2": 0}
        )

    def test_preserve_incumbent_without_truth_at_inference(self):
        lessons = [cue(3), cue(4)]
        model = EffectMap.fit(I, np.arange(64), lessons, I[[9, 8]])
        protection = Evidence.fit([cue(3), cue(4)], np.array([1, 1]), lessons)
        base = I[[1, 2]].copy()
        saved = base.copy()
        scores, use = protection.read(lessons, base, model)
        np.testing.assert_array_equal(use, [False, True])
        np.testing.assert_array_equal(scores.argmax(1), [1, 8])
        self.assertEqual(np.argsort(-scores[1])[1], 2)
        np.testing.assert_array_equal(base, saved)

    def test_parts_are_an_explicit_optional_channel(self):
        lessons = [replace(cue(i), parts=I[[i + 3]]) for i in (0, 1)]
        m = EffectMap.fit(I, np.arange(64), lessons, I[:2])
        tree = EffectMap.fit(I, np.arange(64), expand(lessons), I[:2])
        proof = Evidence.fit([cue(9)], [0], lessons)
        base = np.zeros((1, 64))
        q = replace(cue(10), parts=I[[4]])
        self.assertFalse(proof.read([q], base, m)[1][0])
        x, active = proof.read([q], base, m, fallback=tree)
        self.assertTrue(active[0])
        self.assertEqual(x.argmax(), 1)

    def test_real_router_can_reject_and_cannot_execute(self):
        axis = np.repeat(np.arange(64), 8)
        lessons = [cue(1), cue(2)]
        model = GroundedRouter.fit(
            [cue(i) for i in axis],
            axis,
            np.tile(np.arange(4), 128),
            np.repeat(np.arange(128), 4),
            I,
            np.arange(64),
            lessons,
            I[4:6],
        )
        q = model.route(cue(1))
        self.assertEqual(q.ranking[0], LABELS[1])
        self.assertEqual(q.supported_candidates, ())
        self.assertFalse(q.execution_permitted)
        self.assertEqual(
            model.route(Stimulus(I[0], np.zeros((1, 64)), EMPTY)).supported_candidates,
            (),
        )

    def test_isolated_fragment_does_not_authorize_a_candidate(self):
        e = Evidence.fit([cue(0)], [1], [cue(2, 3), cue(4)])
        q = [
            replace(cue(10), parts=I[[2]]),
            replace(cue(10), parts=I[[2, 3]]),
            cue(3),
            cue(4),
        ]
        np.testing.assert_array_equal(
            e.support(q, [True, True, True, False]), [False, True, True, False]
        )

    def test_lone_token_in_long_unknown_word(self):
        e = Evidence.fit([cue(0)], [1], [cue(1), cue(2)])
        query = [cue(1, 8, 9, 10, 11)]
        self.assertTrue(e.support(query, [True], single=True)[0])
        self.assertFalse(e.support(query, [True])[0])

    def test_vocabulary_boundary(self):
        data = panels([])
        self.assertFalse(words(data["lesson"]) & words(data["challenge"]))
        with self.assertRaises(ValueError):
            panels([data["challenge"][0].upper()])
        with self.assertRaises(ValueError):
            panels(list(data["query"]))


class ActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.data, cls.probes, cls.truth = world(917, 0.0)
        train, cls.test = split(SPLITS[0])
        cls.items = [
            Lesson(cue(i), cue(j + 8), cls.data[k]) for k in train for i, j in [GRID[k]]
        ]
        cls.graph = ActionSpace.fit(cls.bank, cls.items)

    def test_held_compositions_predict_new_states(self):
        self.assertEqual(self.bank.basis.shape, (64, 3))
        self.assertFalse(self.graph.execution_permitted)
        for k in self.test:
            i, j = GRID[k]
            inputs = (cue(i), cue(j + 8))
            self.assertIsNone(self.graph.action(*inputs, mode="seen"))
            for mode in ("rectangle", "sync"):
                a = self.graph.action(*inputs, mode=mode)
                self.assertEqual(self.bank.scores(a).argmax(), k)
                np.testing.assert_allclose(
                    self.bank.predict(a, self.probes), self.truth[k], atol=2e-6
                )

    def test_independent_slot_orders(self):
        other = ActionSpace.fit(self.bank, self.items[::-1])
        np.testing.assert_allclose(
            self.graph.action(cue(0), cue(13)), other.action(cue(0), cue(13)), atol=2e-6
        )
        self.assertIsNone(self.graph.action(cue(55), cue(8)))
        with self.assertRaises(ValueError):
            ActionSpace.fit(self.bank, [*self.items, self.items[0]])

    def test_cut_has_no_extrapolation(self):
        self.assertNotIn(
            (0, 1), synchronize({(0, 0): np.eye(3), (1, 1): np.eye(3)}, 2, 2)
        )
        self.assertIsNone(self.bank.predict(None, I))
        self.assertIsNone(self.bank.predict(np.eye(3), I))
        with self.assertRaises(TypeError):
            self.graph.edges[(0, 1)] = np.eye(3)

    def test_long_path_needs_no_shared_rectangle(self):
        edges = {
            (0, 0): rotation(1, 2),
            (1, 0): rotation(3, 2),
            (1, 1): rotation(3, 4),
            (2, 1): rotation(5, 4),
            (2, 2): rotation(5, 6),
        }
        result = synchronize(edges, 3, 3)
        np.testing.assert_allclose(result[0, 2], rotation(1, 6), atol=2e-6)

    def test_collapsed_or_unobserved_directions(self):
        zero = np.zeros((4, 64))
        with self.assertRaises(UnresolvedTransition):
            identify(I[:3].T, Observations(I[:4], zero))
        with self.assertRaises(UnresolvedTransition):
            identify(I[:3].T, Observations(zero, I[:4]))
        with self.assertRaises(ValueError):
            Observations(I[:4], I[:3])
        missing = [replace(row, states=Observations(zero, zero)) for row in self.items]
        graph = ActionSpace.fit(self.bank, missing)
        self.assertEqual(graph.rejected, len(self.items))
        self.assertIsNone(graph.action(cue(0), cue(10)))

    def test_each_program_held_twice(self):
        held = np.zeros(64)
        for offsets in SPLITS:
            train, test = split(offsets)
            self.assertFalse(set(train) & set(test))
            held[test] += 1
        np.testing.assert_array_equal(held, np.full(64, 2))
