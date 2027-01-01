"""Blind library selection, lower bounds and minimal provenance."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from experiments.u10.lab import Lab
from experiments.u10.library import build, counts
from experiments.u10.reform import DisagreementLab
from experiments.u10.succession import Successor
from hkb import TemporalMemory, inquire_dynamics
from hkb.screen import filter_supports
from hkb.temporal import evolve
from hkb.theories import FIT, FILTER_LAGS, MAX_DECAY, _Regression, fit_filters
from hkb.witness import Unresolved


def screen(y, s, p, raw):
    return filter_supports(y, s, p, raw, tolerance=FIT, lags=FILTER_LAGS, max_decay=MAX_DECAY)


class Relaxation(unittest.TestCase):
    def setUp(self):
        self.rng = rng = np.random.default_rng(10888)
        self.x, self.p = rng.normal(size=(2, 4, 48))
        self.raw = rng.normal(size=(4, 48, 3))

    def test_true_support_survives_resets_noise_and_boundary(self):
        for lag in range(5):
            for decay in (0., .05, .56, .9, .94):
                error = self.rng.choice((-FIT, FIT), size=self.x.shape)
                y = .4+.2*self.x-.15*self.p+evolve(self.raw[..., 2], lag, decay)+error
                keep, cost = screen(y, self.x, self.p, self.raw)
                self.assertIn((2, lag), keep)
                self.assertEqual(cost, 15)

    def test_preserve_ambiguous_alternatives(self):
        self.raw[..., 1] = self.raw[..., 2]
        y = .4-.11*self.p+evolve(self.raw[..., 2], 3, .61)
        keep, _ = screen(y, self.x, self.p, self.raw)
        self.assertIn((1, 3), keep)
        self.assertIn((2, 3), keep)
        self.assertNotIn((0, 3), keep)

    def test_singular_and_numerical_failure_keep_candidates(self):
        keep, n = screen(self.p, self.x, self.p, self.raw)
        self.assertEqual(len(keep), n)
        with patch("numpy.linalg.lstsq", side_effect=np.linalg.LinAlgError("test")):
            keep, n = screen(self.p+.1*self.x, self.x, self.p, self.raw)
            self.assertEqual(len(keep), n)

    def test_matches_full_profile_on_accepted_supports(self):
        for j in range(3):
            y = .2-.14*self.p+evolve(self.raw[..., j], j+1, .524)
            keep, _ = screen(y, self.x, self.p, self.raw)
            def profile(selected):
                reg = _Regression(self.x[..., None], y, 0, self.p)
                models = fit_filters(reg, self.raw, supports=selected)
                return {(i, lag, rate) for i, lag, rate, _, err in models if err <= FIT}
            self.assertEqual(profile(None), profile(keep))
            self.assertEqual(len(profile(keep)), 1)

    def test_invalid_fitting_panel(self):
        self.raw[0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            screen(self.x, self.p, self.p, self.raw)
        with self.assertRaises(ValueError):
            screen(self.x, self.p[:1], self.p, self.raw[:, :, :1])


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory = build()
        cls.target = w = Successor(10700, "cube")
        cls.snapshot = cls.memory.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
        cls.decision = cls.snapshot.resolve(w.rig)
        cls.by_op = {d.accepted.concept.operation: d for d in cls.memory.history}

    def test_minimal_dependencies_and_audit_log(self):
        d = self.decision
        self.assertTrue(self.target.correct(d))
        self.assertEqual(set(d.consulted), {m.key for m in self.memory.history})
        self.assertEqual(d.recalled, (self.by_op["cube"].key,))
        self.assertEqual(counts(d)["screens"], 30)
        for op, source in self.by_op.items():
            group = source.rig.sources[0].name
            held = self.snapshot.without(group)
            if op == "cube":
                with self.assertRaises(Unresolved):
                    held.forecast(self.target.rig, self.target.hidden()[0])
            else:
                self.assertIs(held.resolve(self.target.rig), d)
        self.assertIs(self.snapshot.resolve(self.target.rig), d)

    def test_same_evidence_and_predictions_as_full_search(self):
        w = self.target
        full = inquire_dynamics(w.schedule, w.read, seed=w.seed, reform="exhaustive")
        self.assertEqual(full.trace, self.decision.trace)
        self.assertEqual(full.accepted.concept, self.decision.accepted.concept)
        self.assertLess(counts(self.decision)["fits"], counts(full)["fits"]//2)
        x, _ = w.hidden()
        np.testing.assert_allclose(full.forecast(x), self.decision.forecast(x), atol=1e-12)

    def test_known_dictionary_is_an_independent_control(self):
        w = self.target
        direct = inquire_dynamics(w.schedule, w.read, seed=w.seed, reform="screened_full")
        self.assertEqual(self.decision.accepted, direct.accepted)
        self.assertEqual(counts(direct), counts(self.decision))
        self.assertEqual(direct.trace, self.decision.trace)
        self.assertFalse(direct.recalled)
        for owner in self.memory.history:
            self.assertNotIn(owner.rig.sources[0].name, direct.origin.groups)

    def test_no_oracle_when_definition_is_missing(self):
        w = self.target
        held = self.memory.without(self.by_op["cube"].rig.sources[0].name)
        attempted = held.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
        self.assertIsNone(attempted.resolve(w.rig))
        self.assertEqual(len(attempted.history[-1].consulted), 2)
        self.assertEqual(attempted.history[-1].recalled, ())

    def test_order_does_not_change_dependencies(self):
        w = self.target
        rev = TemporalMemory(self.memory.history[::-1])
        new = rev.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
        self.assertEqual(new.resolve(w.rig).key, self.decision.key)

    def test_duplicate_template_is_not_an_extra_vote(self):
        a = DisagreementLab(10803, "cube")
        extended = self.memory.learn(a.schedule, a.read, seed=a.seed)
        w = self.target
        result = extended.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
        d = result.resolve(w.rig)
        self.assertEqual(len(d.consulted), 4)
        self.assertEqual(len(d.recalled), 1)
        self.assertEqual(counts(d), counts(self.decision))

    def test_simple_recall_and_failed_template(self):
        a = Lab(10400, "delayed")
        memory = TemporalMemory().learn(a.schedule, a.read, seed=a.seed)
        for kind in ("delayed", "product"):
            w = Lab(10400, kind, release=1)
            new = memory.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
            result = new.resolve(w.rig)
            self.assertTrue(w.correct(result))
            self.assertEqual(bool(result.recalled), kind == "delayed")
            self.assertEqual(new.without(a.rig.sources[0].name).resolve(w.rig) is None,
                             kind == "delayed")

    def test_recalled_contrast_can_have_recalled_ingredients(self):
        a = Lab(10804, "product")
        seeds = self.memory.learn(a.schedule, a.read, seed=a.seed)
        w = self.target
        new = seeds.learn(w.schedule, w.read, seed=w.seed, transfer=True, screened=True)
        d = new.resolve(w.rig)
        self.assertTrue(w.correct(d))
        self.assertEqual(set(d.recalled), {self.by_op["cube"].key, seeds.history[-1].key})
        self.assertIsNone(new.without(a.rig.sources[0].name).resolve(w.rig))

    def test_source_overlap_rejected(self):
        w = self.target
        compromised = replace(w.rig, sources=self.by_op["square"].rig.sources)
        with patch.object(w, "rig", compromised), self.assertRaisesRegex(ValueError, "overlapping"):
            self.memory.learn(replace(w.schedule, rig=compromised), w.read, seed=w.seed,
                              transfer=True, screened=True)

    def test_opt_in_required(self):
        with self.assertRaises(ValueError):
            self.memory.learn(self.target.schedule, self.target.read, seed=10700, screened=True)
