"""Mechanisms, negative controls and persistent counterfactual memory."""
from dataclasses import replace
from io import BytesIO
import unittest
import numpy as np
from experiments.u09.world import World, KINDS, LAWS, PORTS
from hkb import CausalMemory, Source, investigate_mechanism
from hkb.mechanism import Equation, _order
from hkb.witness import Acquisition, Unresolved, codes, inspect_sources


def study(w, **kw):
    return investigate_mechanism(w.rig, w.read, seed=w.seed, **kw)


class Sources(unittest.TestCase):
    def test_codes_are_centered_and_orthogonal(self):
        for n in range(4, 16):
            p = codes(n, 9100, "orthogonal")
            np.testing.assert_array_equal(p.sum(axis=0), np.zeros(n))
            np.testing.assert_array_equal(p.T@p, len(p)*np.eye(n))

    def test_blind_calibration_identifies_hidden_and_declared_links(self):
        for fault in ("clean", "declared", "transfer", "residual", "combined", "common"):
            w = World(9100, sensors=fault)
            d = inspect_sources(Acquisition(w.rig, w.read), seed=w.seed)
            self.assertEqual(set(d.pairs), w.links, fault)
            self.assertEqual(d.status, "insufficient_sources" if fault == "common" else "ready")
            for group in d.groups:
                self.assertLessEqual(len(set(group) & set(d.discovery+d.audit)), 1)
            self.assertFalse(set(d.discovery) & set(d.audit))

    def test_common_ancestor_transitive_closure(self):
        w = World(9100)
        rig = replace(w.rig, sources=(Source("a", ("u",)), Source("b", ("u", "v")),
                                      Source("c", ("v",)), *w.rig.sources[3:]))
        result = inspect_sources(Acquisition(rig, w.read), seed=1, policy="metadata")
        self.assertIn(("a", "b", "c"), result.groups)
        with self.assertRaises(ValueError):
            replace(rig, sources=(Source("a", ("nominal",)), *rig.sources[1:]))

    def test_invalid_controls_block_scientific_measurements(self):
        for fault in ("common", "gain", "pickup", "dead"):
            d = study(World(9100, sensors=fault))
            self.assertEqual(d.status, "insufficient_sources")
            self.assertEqual([r[0] for r in d.trace], ["standard", "disconnected"])
            self.assertIsNone(d.candidate)

    def test_cannot_use_unverified_policy_or_unavailable_switch(self):
        w = World(9100)
        for kwargs in (dict(calibration="names"), dict(calibration="metadata"),
                       dict(context="oracle"), dict(routing="adaptive")):
            with self.assertRaises(ValueError):
                study(w, **kwargs)
        with self.assertRaises(ValueError):
            replace(w.rig, ports=("drive", *PORTS[1:]))
        with self.assertRaises(ValueError):
            replace(w.rig, laws=(LAWS[0], *LAWS))

    def test_unknown_when_random_code_is_singular(self):
        seed = next(i for i in range(200)
                    if np.linalg.matrix_rank(np.column_stack((np.ones(8), codes(6, i, "random")))) < 7)
        d = study(World(seed), calibration="random")
        self.assertEqual(d.status, "unidentified")
        self.assertEqual(d.exposures, 128)
        self.assertIsNone(d.accepted)

    def test_malformed_packets_are_not_scientific_results(self):
        w = World(9100)
        for change in (
                lambda p: replace(p, subjects=p.subjects[::-1]),
                lambda p: replace(p, executed=replace(p.executed, sources=p.executed.sources[::-1])),
                lambda p: replace(p, executed=replace(p.executed, blocks=())),
                lambda p: replace(p, executed=replace(p.executed, route=())),
                lambda p: replace(p, readings=p.readings[:, :, 1:]),
                lambda p: replace(p, readings=np.full(p.readings.shape, np.nan))):
            with self.assertRaises(ValueError):
                investigate_mechanism(w.rig, lambda q: change(w.read(q)), seed=1)


class Mechanisms(unittest.TestCase):
    def test_full_graph_with_interactions_and_bystander(self):
        for kind in KINDS:
            w = World(9100, kind, "combined")
            d = study(w)
            self.assertEqual(d.status, "conditional", kind)
            self.assertEqual(set(d.accepted.axes), set(w.axes))
            self.assertEqual(d.accepted.structure, w.truth)
            self.assertEqual({(p.cause, p.via) for p in d.paths}, w.mediators)
            self.assertTrue(all(p.passed for p in d.paths))
            self.assertEqual(len(d.origin.facts), len(d.trace))
            self.assertEqual(len(d.origin.subjects), d.exposures)
            self.assertTrue(d.transfer.passed)

    def test_target_never_enters_mixture(self):
        w = World(9100)
        d = study(w)
        def shifted(q):
            p = w.read(q)
            if q.kind == "scan":
                p.readings[0, :, :, 0] += .11
                p.readings[1, :, :, 0] -= .11
            return p
        alt = investigate_mechanism(w.rig, shifted, seed=w.seed)
        self.assertEqual(alt.candidate, d.candidate)
        self.assertNotEqual(alt.key, d.key)

    def test_never_refit_on_held_out_sources(self):
        w = World(9100)
        d = study(w)
        bad = study(World(9100, fault="drift"))
        self.assertEqual(bad.candidate, d.candidate)
        self.assertFalse(bad.transfer.passed)
        self.assertIsNone(bad.accepted)
        self.assertEqual(bad.status, "transfer_failed")
        self.assertEqual(study(World(9100, fault="rank")).status, "rank")
        self.assertEqual(study(World(9100, fault="nonlinear")).status, "transfer_failed")

    def test_inconsistent_auditors_cannot_be_swapped_out(self):
        w = World(9100)
        def changed(q):
            p = w.read(q)
            if q.kind == "transfer":
                p.readings[0, 0, :, 0] += .3
            return p
        d = investigate_mechanism(w.rig, changed, seed=9100)
        self.assertEqual(d.status, "witness_conflict")
        self.assertIsNone(d.accepted)
        self.assertEqual(d.trace[-1][0], "transfer")

    def test_context_controls_signal_sign(self):
        w = World(9100, "interaction")
        d = study(w)
        a, b, m = w.axes
        model = d.accepted
        self.assertIn((a, m), model.mediators)
        def effect(v):
            return model.predict({a: .5, b: v})[0]-model.predict({a: -.5, b: v})[0]
        self.assertLess(effect(.5)*effect(-.5), 0)
        self.assertAlmostEqual(effect(0), 0.)
        self.assertTrue(all(abs(p.predicted) > .05 for p in d.paths))
        self.assertEqual(d.exposures, study(w, context="random").exposures)

    def test_cycle_is_not_executable(self):
        with self.assertRaisesRegex(Unresolved, "cycle"):
            _order([Equation("a", 0., ((("b",), 1.),)), Equation("b", 0., ((("a",), 1.),))])

    def test_repeated_vs_polarity_following_contamination(self):
        w = World(9300, fault="ghost", switch=True)
        wrong = study(w)
        good = study(w, routing="cyclic")
        upstream = study(World(9300, fault="upstream", switch=True), routing="cyclic")
        self.assertNotEqual(wrong.accepted.structure, w.truth)
        self.assertEqual(good.accepted.structure, w.truth)
        self.assertGreater(good.conflicts, 0)
        self.assertEqual(upstream.conflicts, 0)
        self.assertNotEqual(upstream.accepted.structure, w.truth)

    def test_adaptive_cost_and_mixing_on_two_bad_contacts(self):
        clean = World(9400, switch=True)
        damaged = World(9400, fault="double", contacts=(0, 5), switch=True)
        low = study(clean, routing="adaptive")
        high = study(damaged, routing="adaptive")
        self.assertLess(low.exposures, high.exposures)
        self.assertEqual(high.exposures, study(damaged, routing="five").exposures)
        self.assertEqual(high.accepted.structure, damaged.truth)
        ordered = [high.accepted.mixing[high.accepted.axes.index(k)] for k in damaged.axes]
        np.testing.assert_allclose(ordered, damaged.mix, atol=.01)

    def test_route_disagreement_blocks_readout(self):
        w = World(9300, switch=True)
        def bad(q):
            p = w.read(q)
            if q.kind == "scan":
                p.readings[0] += .15*q.repeat
            return p
        d = investigate_mechanism(w.rig, bad, seed=9300, routing="adaptive")
        self.assertEqual(d.status, "route_conflict")
        self.assertIsNone(d.accepted)


class CausalRecall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = cls.w = World(9100, "cascade", "combined", switch=True)
        tape = BytesIO()
        cls.memory = CausalMemory().learn(w.rig, w.read, seed=w.seed, archive=tape)
        cls.tape = tape.getvalue()
        cls.d = cls.memory.history[0]
        cls.joint, cls.actions, cls.answers = w.test()

    def test_subject_specific_counterfactual(self):
        c = self.memory.counterfactual(self.joint, self.actions)
        self.assertEqual(c.decision, self.d.key)
        self.assertEqual(c.observation, self.joint.key)
        base = np.array(self.joint.target.base)
        self.assertLess(np.mean(abs(np.array(c.predicted)/base-1-self.answers)), .01)
        self.assertTrue(np.allclose(np.array(c.factual)+c.effect, c.predicted))
        no_action = self.memory.counterfactual(self.joint, {})
        np.testing.assert_allclose(no_action.effect, 0., atol=1e-12)

    def test_freeze_mediator_changes_the_effect(self):
        a, _, c, d = self.w.axes
        moving = self.memory.counterfactual(self.joint, {a: .5})
        held = self.memory.counterfactual(self.joint, {a: .5, c: 0., d: 0.})
        self.assertGreater(np.mean(abs(np.subtract(moving.effect, held.effect))), .01)
        np.testing.assert_array_equal(dict(held.latent)[c], np.zeros(64))

    def test_unavailable_action_and_reused_origin(self):
        for action in ({"missing": 0.}, {self.w.axes[0]: .651}, {self.w.axes[0]: np.nan},
                       self.actions[:2], {self.w.axes[0]: True}):
            with self.assertRaises(ValueError):
                self.memory.counterfactual(self.joint, action)
        reused = replace(self.d, origin=self.d.origin.merge(self.joint.origin))
        with self.assertRaises(ValueError):
            CausalMemory((reused,)).counterfactual(self.joint, {})

    def test_conflict_and_source_withdrawal(self):
        key = self.d.independence.audit[0]
        self.assertEqual(self.memory.affected(key), (self.d,))
        held = self.memory.without(key)
        with self.assertRaises(Unresolved):
            held.counterfactual(self.joint, {})
        with self.assertRaises(ValueError):
            held.without("missing")
        self.assertIs(self.memory.resolve(LAWS), self.d)
        different = World(9101, "partial")
        conflict = self.memory.learn(different.rig, different.read, seed=different.seed)
        self.assertIsNone(conflict.resolve(LAWS))
        self.assertIsNone(CausalMemory(conflict.history[::-1]).resolve(LAWS))

    def test_archive_reissues_requests_without_the_world(self):
        restored = CausalMemory().replay(self.w.rig, BytesIO(self.tape), expected=self.d.key)
        self.assertEqual(restored, self.memory)
        self.assertIs(restored.replay(self.w.rig, BytesIO(self.tape), expected=self.d.key), restored)
        with self.assertRaises(ValueError):
            restored.replay(self.w.rig, BytesIO(self.tape), expected="other-decision")
        with self.assertRaises(ValueError):
            restored.replay(World(9101).rig, BytesIO(self.tape), expected=self.d.key)

    def test_changed_observation_breaks_archive_identity(self):
        with np.load(BytesIO(self.tape), allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        arrays[self.d.trace[0][1]][0, 0, 0, 0] += 1e-7
        altered = BytesIO()
        np.savez(altered, **arrays)
        altered.seek(0)
        with self.assertRaises(ValueError):
            CausalMemory().replay(self.w.rig, altered, expected=self.d.key)


class DiagnosticBoundaries(unittest.TestCase):
    def test_real_and_artifactual_edge_have_identical_fixed_readings(self):
        real = World(9300, switch=True)
        real.terms[-1][(0,)] = .14
        pickup = World(9300, switch=True, fault="ghost")
        self.assertNotEqual(real.truth, pickup.truth)
        self.assertEqual(study(real).key, study(pickup).key)
        for w in (real, pickup):
            self.assertEqual(study(w, routing="adaptive").accepted.structure, w.truth)

    def test_error_before_the_switch_cannot_be_distinguished(self):
        real = World(9300, switch=True)
        real.terms[-1][(0,)] = .14
        upstream = World(9300, switch=True, fault="upstream")
        self.assertNotEqual(real.truth, upstream.truth)
        self.assertEqual(study(real, routing="adaptive").key, study(upstream, routing="adaptive").key)

    def test_same_probe_cannot_count_as_another_witness(self):
        w = World(9100)
        session = Acquisition(w.rig, w.read)
        one = w.rig.sources[0].name
        for sources in ((one, one), ("other",), ()):
            with self.assertRaises(ValueError):
                session.ask("scan", sources, [[0.]*6])
        session.ask("scan", (one,), [[0.]*6])
        with self.assertRaises(ValueError):
            session.ask("scan", (one,), [[0.]*6])
