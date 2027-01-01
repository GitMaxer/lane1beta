"""Hidden dynamics, falsification, concept evolution and causal time order."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.u07.samples import cases
from experiments.u10.lab import Lab, LAWS, PORTS, TICKS
from experiments.u10.reform import DisagreementLab
from experiments.u10.innovations import Disturbance
from experiments.u10.succession import Successor
from hkb import TemporalMemory, Panel, inquire_dynamics, detect_innovation
from hkb.temporal import Concept, evolve, infer_basis
from hkb.timeline import Wave
from hkb.witness import Unresolved


def learn(w, **kw):
    return inquire_dynamics(w.schedule, w.read, seed=w.seed, **kw)


class Dynamics(unittest.TestCase):
    def test_exact_convolution_and_episode_reset(self):
        x = np.zeros((2, 20))
        x[0, 0] = 1.
        z = evolve(x, 3, .7)
        np.testing.assert_allclose(z[0, 3:], .3*.7**np.arange(17))
        self.assertTrue(np.all(z[:, :3] == 0) and np.all(z[1] == 0))
        for lag, rate in ((-1, .2), (0, 1.), (1, -.1), (2, np.nan)):
            with self.assertRaises(ValueError):
                evolve(x, lag, rate)

    def test_hidden_dynamics_are_not_actuators(self):
        w = Lab(10100, "multiscale")
        d = learn(w)
        self.assertTrue(w.correct(d))
        self.assertEqual(len(d.basis.modes), 4)
        self.assertEqual(sum(m.port == PORTS[w.a] for m in d.basis.modes), 2)
        for q in w.log:
            self.assertTrue(all(len(row) == 3 for row in q.commands))
            self.assertEqual(q.stage == "impulse", q.auxiliary_only)
        self.assertEqual(d.search.family, "recurrence")
        self.assertGreater(min(e for _, e in d.surprises), .003)
        self.assertEqual(len(d.audit_errors), 2)
        self.assertEqual(d.accepted.concept.delay, w.lag)
        self.assertLess(abs(d.accepted.concept.decay-w.decay), .02)

    def test_unsupported_geometry(self):
        with self.assertRaises(Unresolved):
            infer_basis(PORTS, np.zeros((3, 32, 4)))
        with self.assertRaises(ValueError):
            infer_basis(PORTS, np.full((3, 32, 4), np.nan))
        with self.assertRaises(ValueError):
            Concept((1, 0))
        with self.assertRaises(ValueError):
            Concept((0,), 2, 1.)

    def test_future_commands_have_no_effect_on_prefix(self):
        w = Lab(10100, "delayed")
        d = learn(w)
        x, _ = w.hidden()
        old = d.forecast(x)
        x[:, 23:] *= -1
        np.testing.assert_array_equal(old[:, :23], d.forecast(x)[:, :23])
        x[0, 0, 0] = 1.01
        with self.assertRaises(ValueError):
            d.forecast(x)

    def test_surviving_linear_law_does_not_grow(self):
        w = Lab(10100, "linear")
        d = learn(w)
        self.assertTrue(w.correct(d))
        self.assertEqual(d.search.family, "original")
        self.assertIsNone(d.question)
        self.assertIsNone(d.accepted.concept)

    def test_no_vocabulary_no_delayed_law(self):
        w = Lab(10100, "delayed")
        self.assertEqual(learn(w, depth=2).status, "outside_vocabulary")
        self.assertEqual(learn(w, depth=0).status, "outside_vocabulary")

    def test_schedule_must_be_disjoint_and_bounded(self):
        w = Lab(10100, "product")
        pulse = np.zeros((TICKS, len(PORTS)))
        pulse[0, 1] = -1.
        for options in (dict(audits=w.schedule.opening), dict(frontier=w.schedule.challenges),
                        dict(revision=[pulse]),
                        dict(revision=w.schedule.audits), dict(reversal=1),
                        dict(challenges=np.ones((2, 48, 3))*2)):
            with self.assertRaises(ValueError):
                replace(w.schedule, **options)
        for kwargs in (dict(policy="oracle"), dict(depth=4), dict(seed=-1), dict(reform="oracle")):
            with self.assertRaises(ValueError):
                inquire_dynamics(w.schedule, w.read, **{"seed": 1, **kwargs})
        self.assertFalse(w.log)

    def test_malformed_waves_are_rejected(self):
        w = Lab(10100, "product")
        for transform in (lambda p: replace(p, ticks=p.ticks[::-1]),
                          lambda p: replace(p, executed=replace(p.executed, polarity=-1)),
                          lambda p: replace(p, values=p.values[..., 1:]),
                          lambda p: replace(p, values=np.full(p.values.shape, np.inf))):
            def read(q):
                p = w.read(q)
                return transform(p) if isinstance(q, Wave) else p
            with self.assertRaises(ValueError):
                inquire_dynamics(w.schedule, read, seed=w.seed)


class Rivals(unittest.TestCase):
    def test_counterexample_is_used_only_to_discard(self):
        w = Lab(10100, "product")
        d = learn(w)
        self.assertEqual(len(d.search.alternatives), 2)
        self.assertEqual(len(w.log), 30)
        self.assertEqual(sum(q.stage == "refute" for q in w.log), 2)
        self.assertIn(d.accepted, d.search.alternatives)
        pool = d.basis.project(w.schedule.challenges)
        left, right = (m.predict(pool) for m in d.search.alternatives)
        optimal = np.argmax(np.mean((left-right)**2, axis=1))
        self.assertEqual(d.question, optimal)
        self.assertFalse(set(d.independence.discovery) & set(d.independence.audit))

    def test_unresolvable_twins_preserve_a_range(self):
        w = Lab(10100, "product", fault="alias")
        d = learn(w)
        self.assertEqual(d.status, "indistinguishable")
        self.assertIsNone(d.question)
        self.assertEqual(len(d.survivors), 2)
        self.assertFalse(any(q.stage == "audit" for q in w.log))
        x, _ = w.hidden()
        lo, hi = d.envelope(x)
        self.assertGreater(np.max(hi-lo), .01)
        with self.assertRaises(Unresolved):
            d.forecast(x)

    def test_rejected_law_cannot_publish(self):
        a = learn(Lab(10100, "product"))
        d = learn(Lab(10100, "product", fault="shift"))
        self.assertEqual(d.status, "audit_failed")
        self.assertEqual(d.search, a.search)
        self.assertEqual(d.errors, a.errors)
        self.assertIsNone(d.accepted)
        with self.assertRaises(Unresolved):
            d.envelope(np.zeros((1, 48, 3)))

    def test_disagreement_synthesizes_new_class(self):
        for shape in ("square", "cube", "absolute"):
            w = DisagreementLab(10300, shape)
            d = learn(w)
            self.assertTrue(w.correct(d))
            self.assertGreater(min(d.errors), .003)
            self.assertEqual(d.reconsidered.family, "contrast")
            self.assertEqual(len(d.new_questions), 2)
            self.assertEqual(len({q.commands for q in w.log if q.stage in ("refute", "reform")}), 3)
            self.assertEqual(learn(w, reform="stop").status, "refuted")
            self.assertEqual(learn(w, reform="fixed").status, "refuted")

    def test_reformulation_does_not_train_on_the_falsifying_answer(self):
        w = DisagreementLab(10300, "square")
        d = learn(w)
        def read(q):
            p = w.read(q)
            if isinstance(q, Wave) and q.stage == "refute":
                p.values[:, :, 0] += .3*q.polarity
            return p
        altered = inquire_dynamics(w.schedule, read, seed=w.seed)
        self.assertNotEqual(altered.errors, d.errors)
        self.assertNotEqual(altered.key, d.key)
        self.assertEqual(altered.reconsidered, d.reconsidered)
        self.assertEqual(altered.audit_errors, d.audit_errors)

    def test_unknown_threshold_stays_unknown(self):
        d = learn(DisagreementLab(10300, "threshold"))
        self.assertEqual(d.status, "refuted")
        self.assertFalse(d.reconsidered.alternatives)
        self.assertIsNone(d.accepted)

    def test_noise_and_dependent_sources(self):
        for fault, status in (("noise", "source_disagreement"), ("common", "insufficient_sources")):
            self.assertEqual(learn(Lab(10100, "product", fault=fault)).status, status)

    def test_earlier_reversal_and_independent_bypass(self):
        pickup = Lab(10100, "linear", fault="pickup")
        d = learn(pickup)
        self.assertTrue(d.shared_bias and pickup.correct(d))
        unverified = learn(Lab(10100, "linear", fault="pickup", reversal=False))
        self.assertEqual(unverified.status, "unverified_frontend")
        true = learn(Lab(10100, "product"))
        false = learn(Lab(10100, "linear", fault="upstream"))
        self.assertEqual(true.key, false.key)
        bypass = learn(Lab(10100, "linear", fault="upstream", bypass=True))
        self.assertEqual(bypass.status, "upstream_conflict")
        self.assertIsNone(bypass.accepted)


class Vocabulary(unittest.TestCase):
    def test_definitions_and_masked_parent(self):
        w = DisagreementLab(10300, "square")
        memory = TemporalMemory().learn(w.schedule, w.read, seed=w.seed)
        d = memory.resolve(w.rig)
        vocab = memory.definitions(w.rig)
        term = d.accepted.concept
        for c in (term, term.primary, term.rival):
            self.assertEqual(vocab[c.key(d.basis)], c)
        observed = {"drive": ("1", np.ones(TICKS), np.zeros(TICKS)),
                    "r0": ("1", np.ones(TICKS), np.zeros(TICKS))}
        panel = Panel(LAWS[0], cases((LAWS[0],), "fresh", observed, hide="r0"))
        measured = Panel(LAWS[0], cases((LAWS[0],), "fresh", observed))
        history = w.hidden()[0][0]
        np.testing.assert_allclose(d.read(panel, history), 1+d.forecast([history])[0])
        with self.assertRaises(ValueError):
            d.read(measured, history)
        with self.assertRaises(ValueError):
            d.read(panel, history[:-1])

    def test_reuse_rebinds_roles_refits_and_withdraws_transitively(self):
        w = Lab(10400, "multiscale")
        first = TemporalMemory().learn(w.schedule, w.read, seed=w.seed)
        self.assertIs(first.learn(w.schedule, w.read, seed=w.seed), first)
        target = Lab(10400, "multiscale", release=1)
        target.b, target.c = target.c, target.b
        target.weight *= -1.14
        second = first.learn(target.schedule, target.read, seed=target.seed, transfer=True)
        d = second.resolve(target.rig)
        self.assertTrue(target.correct(d))
        self.assertEqual(d.search.family, "recalled")
        self.assertEqual(len(d.search.alternatives), 2)
        self.assertEqual(d.recalled, (first.history[0].key,))
        self.assertNotEqual(first.history[0].accepted.coefficients, d.accepted.coefficients)
        group = w.rig.sources[0].name
        held = second.without(group)
        self.assertEqual(len(held.affected(group)), 2)
        self.assertFalse(held.definitions(target.rig))
        self.assertIsNotNone(second.resolve(target.rig))
        with self.assertRaises(Unresolved):
            held.forecast(target.rig, target.hidden()[0])
        with self.assertRaises(ValueError):
            held.without("unknown")

    def test_reusing_evidence_is_not_transfer(self):
        w = Lab(10400, "delayed")
        d = learn(w)
        with self.assertRaises(ValueError):
            inquire_dynamics(w.schedule, w.read, seed=w.seed, prior=(d,))

    def test_outdated_template_returns_to_discovery(self):
        w = Lab(10400, "product")
        prior = learn(w)
        fresh = Lab(10400, "delayed", release=1)
        result = inquire_dynamics(fresh.schedule, fresh.read, seed=fresh.seed, prior=(prior,))
        self.assertTrue(fresh.correct(result))
        self.assertEqual(result.search.family, "recurrence")


class Unforced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = w = Lab(10500, "delayed")
        cls.original = TemporalMemory().learn(w.schedule, w.read, seed=w.seed)
        cls.law = cls.original.resolve(w.rig)
        cls.s = s = Disturbance(w.seed, "square")
        cls.memory = cls.original.monitor(w.rig, s.schedule, s.read, seed=w.seed)
        cls.d = cls.memory.monitors[0]
        cls.joint, cls.x, cls.y = s.blind()

    def examine(self, kind):
        s = Disturbance(self.w.seed, kind)
        return detect_innovation(self.law, s.schedule, s.read, seed=s.seed)

    def test_masked_read_is_a_forecast_only(self):
        self.assertTrue(self.joint.target.blind)
        self.assertEqual(self.d.status, "predictive")
        self.assertEqual((self.d.candidate.lag, self.d.candidate.power), (self.s.delay_y, 2))
        pred = self.memory.predict_masked(self.w.rig, self.joint, self.x)
        self.assertLess(np.mean(abs(self.y-pred)), .001)
        self.assertEqual(self.memory.history, self.original.history)
        self.assertEqual(self.memory.definitions(self.w.rig), self.original.definitions(self.w.rig))
        with self.assertRaises(ValueError):
            self.memory.predict_masked(self.w.rig, self.joint, self.x[:2])

    def test_future_auxiliaries_and_reset(self):
        aux = (np.asarray(self.joint.x)-1).reshape(8, TICKS, -1)
        p = self.d.candidate
        baseline = self.law.forecast(self.x)
        old = p.forecast(self.law, self.x, aux)
        np.testing.assert_array_equal(old[:, :p.lag], baseline[:, :p.lag])
        aux[0, 20:] += .3
        fresh = p.forecast(self.law, self.x, aux)
        np.testing.assert_array_equal(old[:, :20+p.lag], fresh[:, :20+p.lag])
        np.testing.assert_array_equal(old[1:], fresh[1:])
        self.assertGreater(np.max(abs(old-fresh)), .001)

    def test_withdrawal_separates_parent_and_monitor(self):
        for rig in (self.s.rig, self.w.rig):
            held = self.memory.without(rig.sources[0].name)
            with self.assertRaises(Unresolved):
                held.predict_masked(self.w.rig, self.joint, self.x)
            self.assertEqual(held.resolve(self.w.rig) is None, rig is self.w.rig)
            with self.assertRaises(Unresolved):
                self.d.read(held, self.joint, self.x)
        self.assertIsNotNone(self.memory.resolve(self.w.rig))

    def test_cannot_reuse_parent_chain(self):
        with self.assertRaises(ValueError):
            detect_innovation(self.law, self.w.schedule, self.w.read, seed=self.w.seed)

    def test_no_direction_or_unsuccessful_audit(self):
        for kind, status in (("absent", "no_shared_innovation"), ("late", "no_shared_innovation"),
                             ("future", "unexplained_innovation"), ("shift", "audit_failed")):
            d = self.examine(kind)
            self.assertEqual(d.status, status)
            with self.assertRaises(Unresolved):
                d.read(self.memory, self.joint, self.x)

    def test_equal_observations_do_not_imply_equal_causes(self):
        true, artifact = self.examine("linear"), self.examine("early")
        self.assertEqual(true.status, "predictive")
        self.assertEqual(true.key, artifact.key)
        self.assertEqual(self.examine("bypass").status, "upstream_conflict")


class Succession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = a = DisagreementLab(10600, "cube")
        cls.b = b = Successor(a.seed, "cube")
        cls.first = TemporalMemory().learn(a.schedule, a.read, seed=a.seed)
        cls.second = cls.first.learn(b.schedule, b.read, seed=a.seed, transfer=True)
        cls.d = cls.second.resolve(b.rig)

    def test_second_generation_changes_roles_and_adds_memory(self):
        a, b, d = self.a, self.b, self.d
        self.assertNotEqual(a.b, b.b)
        self.assertTrue(b.correct(d))
        self.assertEqual(d.recalled, (self.first.resolve(a.rig).key,))
        self.assertEqual(d.reconsidered.family, "filtered_contrast")
        self.assertEqual(len(d.new_questions), 2)
        term = d.accepted.concept
        raw = replace(term, delay=0, decay=0.)
        definitions = self.second.definitions(b.rig)
        self.assertNotEqual(term.key(d.basis), raw.key(d.basis))
        for c in (term, raw, term.primary, term.rival):
            self.assertEqual(definitions[c.key(d.basis)], c)
        held = self.second.without(a.rig.sources[0].name)
        self.assertIsNone(held.resolve(b.rig))
        self.assertIsNotNone(self.second.resolve(b.rig))

    def test_same_queries_as_full_search(self):
        cold = learn(self.b)
        self.assertEqual(cold.status, "refuted")
        full = learn(self.b, reform="exhaustive")
        self.assertEqual(self.d.trace, full.trace)
        self.assertEqual(self.d.accepted, full.accepted)
        self.assertLess(self.d.reconsidered.trials[-1][1], full.reconsidered.trials[-1][1])

    def test_wrong_operator_cannot_be_promoted(self):
        other = Successor(self.a.seed, "absolute")
        result = self.first.learn(other.schedule, other.read, seed=self.a.seed, transfer=True)
        self.assertIsNone(result.resolve(other.rig))
        self.assertTrue(result.history[-1].recalled)
        self.assertEqual(result.history[-1].status, "refuted")

    def test_suspended_definition_cannot_be_recalled(self):
        held = self.first.without(self.a.rig.sources[0].name)
        result = held.learn(self.b.schedule, self.b.read, seed=self.a.seed, transfer=True)
        self.assertFalse(result.history[-1].recalled)
        self.assertIsNone(result.resolve(self.b.rig))
