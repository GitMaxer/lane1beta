"""Small algebra and transfer checks without assets, torch, or cross-branch imports."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce.input_geometry.context import (
    Reader,
    ScopeMap,
)
from experiments.knowledge_core_unification.hmce.input_geometry.geometry import (
    TRIADS,
    DualGate,
    Geometry,
    Proposal,
    calibrate,
    training_weights,
)
from experiments.knowledge_core_unification.hmce.input_geometry.sensitivity import (
    dropout,
    sample,
)
from experiments.knowledge_core_unification.hmce.input_geometry.sensory import Stimulus
from experiments.knowledge_core_unification.hmce.input_geometry.transfer import (
    fit_transfer,
    partitions,
)
from experiments.knowledge_core_unification.hmce.schema import LABELS

I = np.eye(64)
EMPTY = np.empty((0, 64))


def cue(i, s):
    return Stimulus(I[i], np.stack((I[i], -I[s])), EMPTY)


class InputGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.axis = np.repeat(np.arange(64), 8)
        cls.state = np.tile(np.arange(4), 128)
        cls.groups = np.repeat(np.arange(128), 4)
        cls.cues = [cue(i, s) for i, s in zip(cls.axis, cls.state, strict=True)]
        cls.model = Geometry.fit(cls.cues, cls.axis, cls.state, cls.groups)

    def test_native_receipt_frozen(self):
        row = I[0].copy()
        c = Stimulus(row, I, EMPTY)
        row[0] = 0
        self.assertEqual(c.pooled[0], 1)
        with self.assertRaises(ValueError):
            c.tokens.flags.writeable = True
        for bad in (np.full(64, np.nan), np.ones(63), np.zeros((1, 64))):
            with self.assertRaises(ValueError):
                Stimulus(bad, I, EMPTY)

    def test_group_mass_and_support(self):
        weights = training_weights(self.axis, self.state, self.groups)
        np.testing.assert_allclose(np.bincount(self.axis, weights=weights), 1)
        for groups in (self.axis, np.zeros(len(self.axis)), self.groups[:-1]):
            with self.assertRaises(ValueError):
                Geometry.fit(self.cues, self.axis, self.state, groups)
        with self.assertRaises(ValueError):
            Geometry.fit(self.cues, self.axis, self.state, self.groups, mode="unknown")

    def test_equal_input_and_polarity_change(self):
        scores, scope = self.model.scores(self.cues)
        self.assertEqual(scores.shape, (512, 64))
        np.testing.assert_array_equal(scores.argmax(1), self.axis)
        np.testing.assert_array_equal(scope.argmax(1), self.state)
        np.testing.assert_allclose(scores[0], scores[3])
        self.assertFalse(self.model.matrix.flags.writeable)

    def test_axis_permutation_is_learned(self):
        shifted = Geometry.fit(self.cues, (self.axis + 7) % 64, self.state, self.groups)
        a, b = shifted.scores([cue(13, 1)])
        self.assertEqual((a.argmax(), b.argmax()), (20, 1))

    def test_no_invented_admissions(self):
        self.assertIsNone(calibrate(I[:7], I[:7, :4], np.arange(7)))
        p = self.model.propose(cue(10, 1))
        self.assertEqual(p.top_two, ())
        self.assertFalse(p.microfield().known.any())
        self.assertFalse(p.execution_permitted)
        with self.assertRaises(ValueError):
            self.model.calibrated(self.cues, self.axis * 4 + self.state, self.groups)

    def test_calibration_single_and_batch(self):
        y = self.axis * 4 + self.state
        fitted = self.model.calibrated(self.cues, y, self.groups + 256)
        self.assertIsNotNone(fitted.gate)
        q = cue(1, 2)
        proposal = fitted.propose(q)
        self.assertTrue(proposal.accepted)
        self.assertEqual(proposal.top_two[0], LABELS[1])
        np.testing.assert_allclose(
            proposal.matrix, fitted.scores([q, cue(2, 1)])[0][0], atol=1e-6
        )
        unknown = Stimulus(np.zeros(64), np.zeros((1, 64)), EMPTY)
        self.assertFalse(fitted.propose(unknown).accepted)

    def test_calibration_rejects_malformed_or_repeated_groups(self):
        a, b = self.model.scores(self.cues)
        y = self.axis * 4 + self.state
        for scores, scope in ((a[:, :-1], b), (a, b[:-1]), (a * np.nan, b)):
            with self.assertRaises(ValueError):
                calibrate(scores, scope, y)
        with self.assertRaises(ValueError):
            self.model.calibrated(self.cues, y, self.groups.astype(float) + 999)
        with self.assertRaises(ValueError):
            self.model.calibrated(self.cues + [self.cues[0]], np.r_[y, y[0]], np.r_[self.groups + 256, 256])

    def test_mixed_not_neutral(self):
        out = []
        for i in range(4):
            proposal = Proposal(I[4] + 0.5 * I[5], np.eye(4)[i], True)
            self.assertEqual(proposal.top_two, LABELS[4:6])
            f = proposal.microfield()
            self.assertEqual(f.known.sum(), 1)
            np.testing.assert_allclose(f.weights(LABELS[4]), TRIADS[i], atol=1e-12)
            out.append(f.vector)
        self.assertFalse(np.array_equal(out[1], out[3]))
        with self.assertRaises(ValueError):
            Proposal(np.ones(64), np.eye(4)[1], True)

    def test_distinct_anchors_and_scope_gate(self):
        q = cue(4, 2)
        repeated = replace(q, tokens=np.repeat(q.tokens, 3, axis=0))
        np.testing.assert_allclose(
            self.model.scores([q])[0], self.model.scores([repeated])[0]
        )
        with self.assertRaises(ValueError):
            Reader(self.model, None, (self.model, self.model))

    def test_same_events_opposite_order(self):
        seq = [[0, 1], [2, 3], [1, 0], [3, 2]]
        views = [Stimulus(I[4], I[indices], EMPTY) for indices in seq]
        y = np.tile(np.arange(4), 8)
        groups = np.repeat(np.arange(8), 4)
        frames = np.zeros(len(y))
        ordered = ScopeMap.fit(views * 8, y, frames, groups)
        flat = ScopeMap.fit(views * 8, y, frames, groups, ordered=False)
        np.testing.assert_array_equal(ordered.scores(views).argmax(1), np.arange(4))
        np.testing.assert_allclose(flat.scores(views)[0], flat.scores(views)[2])
        with self.assertRaises(ValueError):
            ScopeMap.fit(views * 8, y, frames, groups * 0)

    def test_angle_control(self):
        model = replace(self.model, retain_length=True)
        a, _ = self.model.scores(self.cues)
        b, _ = model.scores(self.cues)
        np.testing.assert_array_equal(a.argmax(1), b.argmax(1))
        self.assertEqual(self.model.matrix.nbytes, 64 * 64 * 4)

    def test_strong_angle_alone_is_insufficient(self):
        gate = DualGate((0.6, 0.2), (0.5, 0.2))
        decision = gate.decisions(I[:2] * np.array([[0.01], [1.0]]), np.eye(4)[:2])
        np.testing.assert_array_equal(decision["angular"], [True, True])
        np.testing.assert_array_equal(decision["intersection"], [False, True])
        no_support = replace(gate, magnitude=None)
        self.assertFalse(
            no_support.decisions(I[:2], np.eye(4)[:2])["intersection"].any()
        )

    def test_guard_does_not_reconstruct_erased_energy(self):
        with self.assertRaises(ValueError):
            self.model.calibrated(
                self.cues,
                self.axis * 4 + self.state,
                self.groups + 256,
                intersection=True,
            )
        model = replace(self.model, retain_length=True)
        gated = model.calibrated(
            self.cues, self.axis * 4 + self.state, self.groups + 256, intersection=True
        )
        self.assertTrue(gated.propose(cue(12, 1)).accepted)
        with self.assertRaises(ValueError):
            Geometry.fit(
                self.cues,
                self.axis,
                self.state,
                self.groups,
                mode="pooled",
                retain_length=True,
            )

    def test_partition_unit_is_the_whole_phrase(self):
        axis = np.repeat(np.arange(64), 12)
        groups = np.repeat(np.arange(192), 4)
        split = partitions(axis, groups, 12)
        np.testing.assert_array_equal(split, partitions(axis, groups, 12))
        for k in range(3):
            self.assertFalse(set(groups[split == k]) & set(groups[split != k]))
            np.testing.assert_array_equal(np.bincount(axis[split == k]), np.full(64, 4))
        with self.assertRaises(ValueError):
            partitions(self.axis, self.groups, 12)
        with self.assertRaises(ValueError):
            partitions(axis[:-4], groups[:-4], 12)
        # Standalone splitting must not hide a shared phrase across categories.
        aliased = groups.copy()
        aliased[aliased == 3] = 0
        with self.assertRaises(ValueError):
            partitions(axis, aliased, 0)
        with self.assertRaises(ValueError):
            partitions(axis.astype(float), groups, 12)

    def test_cross_fit_reuses_the_frozen_field(self):
        axis = np.repeat(np.arange(64), 12)
        groups = np.repeat(np.arange(192), 4)
        state = np.tile(np.arange(4), 192)
        cues = [cue(i, s) for i, s in zip(axis, state, strict=True)]
        models = fit_transfer(cues, axis, state, groups)
        self.assertEqual(set(models), {"standard", "mixed", "excluded"})
        for model in models.values():
            self.assertIs(model.field, models["standard"].field)
            self.assertEqual(model.fit_groups, frozenset(groups))
            self.assertEqual(model.matrix.shape, (64, 64))
            self.assertFalse(model.matrix.flags.writeable)
            np.testing.assert_array_equal(model.scores(cues)[0].argmax(1), axis)
            self.assertFalse(model.propose(cues[0]).accepted)

    def test_event_removal_controls_distinct_vectors(self):
        events = I[[2, 1, 2, 0]].astype("<f4")
        rng = np.random.default_rng(42)
        specific, random, removed, total = dropout(events, {events[0].tobytes()}, rng)
        self.assertEqual((removed, total), (1, 3))
        np.testing.assert_array_equal(specific, I[[1, 0]])
        self.assertEqual(len(np.unique(random, axis=0)), 2)
        cleared = sample(self.cues[0], EMPTY, EMPTY)
        self.assertTrue(np.all(self.model.scores([cleared])[0] == 0))
        self.assertFalse(self.model.propose(cleared).accepted)
