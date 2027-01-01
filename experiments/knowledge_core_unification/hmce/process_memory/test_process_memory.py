"""Bounded NumPy tests. No checkpoints, asset downloads, or simulator labels in fitting."""

import unittest
from dataclasses import fields, replace

import numpy as np

from experiments.knowledge_core_unification.hmce.active_causality.model import TOLERANCE
from experiments.knowledge_core_unification.hmce.process_memory.intervention import (
    plan,
    schedule,
)
from experiments.knowledge_core_unification.hmce.process_memory.laws import Law
from experiments.knowledge_core_unification.hmce.process_memory.memory import (
    learn,
    propose,
    qualify,
)
from experiments.knowledge_core_unification.hmce.process_memory.sandbox import (
    AUDIT,
    TEST,
    TRAIN,
    World,
)
from experiments.knowledge_core_unification.hmce.process_memory.selection import (
    design,
    distinguish,
)
from experiments.knowledge_core_unification.hmce.process_memory.separation import (
    Event,
    Journal,
    Unresolved,
    direction,
    partition,
)

START = TRAIN + AUDIT


def fit(world):
    h, a = world.observations()
    return learn(h, a, controls=len(world.wiring))


class SeparationTests(unittest.TestCase):
    def test_group_by_move_not_sign_or_button_order(self):
        x, y = np.eye(64)[:2]
        self.assertEqual(partition(np.stack([x, y, -y, -x])), ((0, 3), (1, 2)))
        self.assertAlmostEqual(abs(direction([x, -x]) @ x), 1)
        with self.assertRaises(Unresolved):
            direction([x, y])

    def test_ambiguous_neighborhood_cannot_chain_merge(self):
        angle = np.array([0, 0.2, 0.4])
        axes = np.column_stack([np.cos(angle), np.sin(angle)])
        with self.assertRaisesRegex(Unresolved, "ambiguous_group"):
            partition(axes)

    def test_blind_or_absent_command_is_not_an_independent_process(self):
        z = np.zeros(64)
        events = [Event(str(i), 0, z, z) for i in range(10)]
        with self.assertRaisesRegex(Unresolved, "weak_action"):
            Journal.learn(events, 2)

    def test_foreign_repeated_or_mismatched_trials(self):
        a, b = np.eye(64)[:2]
        event = Event("trial", 0, a, b)
        with self.assertRaises(ValueError):
            Journal.learn([event, event], 1)
        with self.assertRaises(ValueError):
            Journal.learn([replace(event, command=3)], 1)
        with self.assertRaises(Unresolved):
            Journal.learn([event, replace(event, group="next")], 1)
        with self.assertRaises(ValueError):
            Event("bad", True, a, b)
        with self.assertRaises(ValueError):
            Event("bad", 0, a, np.full(64, np.nan))


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World(8201, "chain")
        cls.h, cls.audit = cls.w.observations()
        cls.log = Journal.learn(cls.h, len(cls.w.wiring))
        cls.memory = qualify(cls.log, cls.audit)

    def test_invalid_phase_state_refuses_negative_and_boolean_aliases(self):
        net=self.memory.network;state=self.memory.state
        for bad in ((-1,)+state[1:],(True,)+state[1:],state[:-1],list(state)):
            with self.assertRaises(ValueError):net.bits(bad)
            with self.assertRaises(ValueError):net.step(bad,0)
            with self.assertRaises(ValueError):net.advance(bad,())
        with self.assertRaises(ValueError):net.step(state,0,coupled=1)

    def test_dual_basis_recovers_overlapping_sensors(self):
        chart = self.log.chart
        self.assertEqual(set(chart.groups), set(self.w.groups))
        self.assertFalse(chart.loads.flags.writeable)
        self.assertFalse(self.log.bits.flags.writeable)
        x = self.w.signals[START:]
        np.testing.assert_allclose(chart.decode(chart.read(x)), x, atol=1e-8)
        with self.assertRaises(Unresolved):
            chart.read(np.full(64, 20.0))

    def test_local_phases_and_directed_dependencies_are_discovered(self):
        net = self.memory.network
        reorder = [self.w.groups.index(g) for g in net.chart.groups]
        self.assertEqual({(reorder[i], reorder[j]) for i, j in net.links}, self.w.links)
        self.assertEqual(sorted(len(p.law.edges) for p in net.processes), [2, 3, 3, 3])
        self.assertEqual(net.cells, 28)
        self.assertFalse(self.memory.execution_permitted)
        with self.assertRaises(Unresolved):
            qualify(self.log, self.audit, independent=True)

    def test_same_visible_state_different_future_under_intervention(self):
        m = self.memory
        for parent, child in m.network.links:
            probe = plan(m, child)
            state = self.w.advance(self.w.states[START], probe.prepare)
            changed = self.w.step(state, probe.change)
            self.assertNotEqual(state, changed)
            np.testing.assert_array_equal(self.w.signal(state), self.w.signal(changed))
            x, y = [m.project(word) for word in probe.words]
            self.assertGreater(np.linalg.norm(x - y), 2 * TOLERANCE)
            for word, prediction in zip(probe.words, (x, y), strict=True):
                result = self.w.advance(self.w.states[START], word)
                np.testing.assert_allclose(self.w.signal(result), prediction, atol=1e-8)
            self.assertEqual(probe.parent, parent)

    def test_frozen_continuation_does_not_consume_history(self):
        m = self.memory
        word = self.w.commands[START:]
        snapshot = m.state
        walking = m
        for a, target in zip(word, self.w.signals[START + 1 :], strict=True):
            walking = walking.advance((a,))
            self.assertLess(np.linalg.norm(walking.project(()) - target), TOLERANCE)
        self.assertEqual(len(word), TEST)
        self.assertEqual(m.state, snapshot)
        np.testing.assert_array_equal(m.project(word), walking.project(()))
        with self.assertRaises(ValueError):
            m.advance((True,))
        with self.assertRaises(ValueError):
            m.project((-1,))

    def test_no_training_review_overlap_or_unverified_export(self):
        with self.assertRaises(ValueError):
            qualify(self.log, self.h)
        with self.assertRaises(ValueError):
            self.memory.challenge(self.audit)
        with self.assertRaises(ValueError):
            propose(self.log, source=propose(self.log))
        with self.assertRaisesRegex(Unresolved, "short_review"):
            qualify(self.log, self.audit[:2])
        with self.assertRaisesRegex(Unresolved, "wrong_prediction"):
            last = replace(self.audit[-1], after=np.full(64, 20.0))
            qualify(self.log, self.audit[:-1] + [last])

    def test_only_local_graphs_leave_the_source(self):
        exported = self.memory.export()
        self.assertEqual(
            [x.name for x in fields(Law)], ["edges", "outputs", "switched"]
        )
        self.assertTrue(all(type(x) is Law for x in exported))
        with self.assertRaises(AttributeError):
            exported[0].outputs = (1,)

    def test_matched_review_has_fixed_budget_and_checks_all_branches(self):
        candidate = propose(self.log)
        words = schedule(candidate, AUDIT)
        self.assertEqual(sum(map(len, words)), AUDIT)
        self.assertGreater(len(words), 1)
        branches = self.w.fork(words)
        anchor = candidate.review(branches)
        self.assertEqual(
            anchor.advance(self.w.commands[TRAIN:START]).state, self.memory.state
        )
        with self.assertRaises(ValueError):
            candidate.review(branches + [branches[0]])
        with self.assertRaises(Unresolved):
            schedule(candidate, 1)

    def test_two_way_influence_uses_pre_action_state(self):
        w = World(8102, "feedback")
        m = fit(w)
        a, b = m.network.links
        self.assertEqual(a, b[::-1])
        self.assertIsNone(m.network.processes[a[0]].gate.phase)
        np.testing.assert_allclose(
            m.project(w.commands[START:]), w.signals[-1], atol=1e-8
        )

    def test_no_invented_edges_for_independent_dynamics(self):
        w = World(8103, "independent")
        h, a = w.observations()
        m = learn(h, a, controls=8, independent=True)
        self.assertEqual(m.network.links, ())
        self.assertIsNone(plan(m, 1))

    def test_sparse_storage_and_balanced_review(self):
        w = World(8207, "wide")
        history, random = w.observations()
        log = Journal.learn(history, 16)
        with self.assertRaisesRegex(Unresolved, "short_review"):
            qualify(log, random)
        candidate = propose(log)
        m = candidate.review(w.fork(schedule(candidate, 64)))
        self.assertEqual(m.network.cells, 46)
        self.assertEqual(len(m.state), 8)
        np.testing.assert_allclose(
            m.project(w.commands[TRAIN:]), w.signals[-1], atol=1e-8
        )


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = fit(World(8601, "chain"))

    def test_rewire_and_replace_only_the_foreign_law(self):
        snapshot = self.source.state
        for scenario, count in (("target", 4), ("foreign", 3)):
            w = World(8601, scenario)
            h, _ = w.observations()
            log = Journal.learn(h[-256:], 8)
            check = design(log, source=self.source)
            trained = check.verify(w.fork(check.words))
            self.assertEqual(sum(p.imported for p in trained.network.processes), count)
            self.assertNotEqual(
                trained.network.chart.groups, self.source.network.chart.groups
            )
            np.testing.assert_allclose(
                trained.project(w.commands[TRAIN:]), w.signals[-1], atol=1e-8
            )
            self.assertEqual(snapshot, self.source.state)

    def test_disagreeing_continuation_is_discovered_without_outcomes(self):
        w = World(8601, "target")
        h, _ = w.observations()
        p = propose(Journal.learn(h[-256:], 8), source=self.source)
        self.assertIsNone(distinguish(p, p))
        other = replace(
            p,
            state=tuple(
                (s + 1) % len(x.law.edges)
                for s, x in zip(p.state, p.network.processes, strict=True)
            ),
        )
        word = distinguish(p, other)
        self.assertIsNotNone(word)
        net = p.network
        self.assertNotEqual(
            net.bits(net.advance(p.state, word)),
            net.bits(net.advance(other.state, word)),
        )

    def test_review_is_committed_before_results(self):
        w = World(8602, "foreign")
        h, _ = w.observations()
        log = Journal.learn(h[-256:], 8)
        check = design(log, source=self.source)
        self.assertEqual(sum(map(len, check.words)), 64)
        branches = w.fork(check.words)
        with self.assertRaises(ValueError):
            check.verify(branches[::-1])
        first = branches[0][0]
        branches[0][0] = replace(first, before=np.full(64, 20.0))
        with self.assertRaises(Unresolved):
            check.verify(branches)

    def test_wrong_transfer_rejected_by_targeted_contrast(self):
        w = World(8212, "foreign")
        h, a = w.observations()
        source = fit(World(8212, "chain"))
        p = propose(Journal.learn(h[-96:], 8), source=source)
        self.assertIsNotNone(p.review([a]))
        with self.assertRaises(Unresolved):
            p.review(w.fork(schedule(p, 64)))

    def test_equal_output_is_not_sufficient_evidence_of_a_visible_gate(self):
        source = fit(World(8609, "chain"))
        w = World(8609, "target")
        history, _ = w.observations()
        log = Journal.learn(history[-160:], len(w.wiring))
        before = design(log, source=source, test_aliases=False)
        after = design(log, source=source)
        self.assertEqual(
            before.candidate.network.processes, after.candidate.network.processes
        )
        for review in (before, after):
            self.assertEqual(sum(map(len, review.words)), AUDIT)
        self.assertEqual(after.invariants, 1)
        self.assertIsNotNone(before.verify(w.fork(before.words)))
        with self.assertRaisesRegex(Unresolved, "wrong_prediction"):
            after.verify(w.fork(after.words))

    def test_visible_reciprocal_controls_survive_invariance_challenges(self):
        w = World(8102, "feedback")
        history, _ = w.observations()
        review = design(Journal.learn(history, 8))
        self.assertEqual(review.invariants, 2)
        memory = review.verify(w.fork(review.words))
        np.testing.assert_allclose(
            memory.project(w.commands[TRAIN:]), w.signals[-1], atol=1e-8
        )
