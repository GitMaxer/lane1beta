"""Mechanisms, calibrated forecasts and exact source-revision handling."""

import unittest

import numpy as np
from knowledge_core import Evidence, KnowledgeCore
from test_knowledge_core import cue, row

from experiments.knowledge_core_unification.hmce import (
    HMCE,
    Dictionary,
    Profile,
    SpaceGraph,
    Trace,
)
from experiments.knowledge_core_unification.hmce.discovery import independent
from experiments.knowledge_core_unification.hmce.space_probe import _data

E = np.eye(64)


def windows(n=24):
    """Two competing linear laws share a tangent line. There is no single global slope."""
    rng = np.random.default_rng(763)
    result = []
    for i in range(n):
        offset = rng.uniform(-0.35, 0.35) * E[4]
        result.append(Trace(str(i), (E[0] + offset, E[1] + offset, E[2] - offset)))
    return tuple(result)


class DiscoveryTests(unittest.TestCase):
    def test_validate_immutable_signals(self):
        x = E[1].copy()
        t = Trace("one", (x,))
        x.fill(0)
        np.testing.assert_array_equal(t.signals[0], E[1])
        with self.assertRaises(ValueError):
            t.signals[0].setflags(write=True)
        for signals in (
            (),
            (E[0],) * 17,
            (np.zeros(64),),
            (np.ones(7),),
            (np.full(64, np.nan),),
        ):
            with self.assertRaises(ValueError):
                Trace("x", signals)
        for w in (0, -1, 0.0, 1.1, True, np.nan):
            with self.assertRaises(ValueError):
                Trace("x", (E[1],), w)

    def test_independence_blocks_aliases_and_partial_replays(self):
        a, b = windows(2)
        for other in (
            Trace(a.group, b.signals),
            Trace("other", a.signals),
            Trace("new", (2 * a.signals[0], E[20])),
        ):
            with self.assertRaises(ValueError):
                independent((a,), (other,))
        with self.assertRaises(ValueError):
            SpaceGraph((a, Trace("renamed", a.signals)))

    def test_growth_without_a_predeclared_inventory(self):
        data = windows()
        for graph in (False, True):
            book = Dictionary(data, neighborhood=graph)
            self.assertEqual(len(book.spaces), 3)
            self.assertEqual(book.locate(E[3]).status, "novel")
            for space in book.spaces.values():
                self.assertEqual(space.basis.shape, (64, 1))
                self.assertAlmostEqual(
                    float(np.linalg.norm(space.center @ space.basis)), 0
                )
                with self.assertRaises(ValueError):
                    space.basis.setflags(write=True)

    def test_repetition_within_one_episode_is_not_evidence(self):
        book = Dictionary((Trace("a", (E[0],) * 12),))
        self.assertEqual(len(book.spaces), 0)
        self.assertEqual(book.repeated, 11)
        self.assertEqual(book.locate(E[0]).status, "empty")
        self.assertEqual(len(Dictionary(windows(3)).spaces), 0)

    def test_tie_is_not_broken_by_input_order(self):
        data = tuple(
            Trace(str(i), (E[0] + i * 0.01 * E[3], E[1] + i * 0.01 * E[3]))
            for i in range(8)
        )
        for order in (data, data[::-1]):
            self.assertEqual(Dictionary(order).locate(E[0] + E[1]).status, "ambiguous")

    def test_noise_and_capacity(self):
        rng = np.random.default_rng(468)
        data = tuple(Trace(str(i), (rng.normal(size=64),)) for i in range(160))
        fixed = Dictionary(data)
        self.assertEqual(fixed.provisional, 128)
        self.assertEqual(fixed.evicted, 32)
        self.assertFalse(Dictionary(data, neighborhood=True).spaces)
        with self.assertRaises(ValueError):
            SpaceGraph((), neighborhood=True, multiscale=True)

    def test_graph_memory_bound_is_explicit(self):
        data = tuple(
            Trace(str(i), tuple(E[0] + 0.001 * i * E[1] for _ in range(16)))
            for i in range(65)
        )
        book = Dictionary(data, neighborhood=True)
        self.assertTrue(book.limited)
        self.assertFalse(book.neighborhood)

    def test_no_cross_episode_or_unknown_hops(self):
        singles = tuple(
            Trace(str(i), (E[i % 2] + i * 0.005 * E[3],)) for i in range(16)
        )
        self.assertFalse(SpaceGraph(singles).links)
        missing = tuple(
            Trace(str(i), (E[0] + i * 0.005 * E[3], E[10 + i], E[1] + i * 0.005 * E[3]))
            for i in range(12)
        )
        self.assertFalse(SpaceGraph(missing).links)


class OperatorTests(unittest.TestCase):
    def test_no_validation_no_forecast(self):
        g = SpaceGraph(windows())
        self.assertEqual(g.predict(E[0]).status, "unconfirmed_link")
        self.assertIsNone(g.predict(E[0]).vector)
        self.assertIsNone(g.predict(E[8]).vector)
        for steps in (True, 0, 9):
            with self.assertRaises(ValueError):
                g.predict(E[0], steps)
        with self.assertRaises(ValueError):
            g.control(E[0], "unknown")

    def test_compose_two_learned_maps_and_no_reverse(self):
        rows = windows()
        g = SpaceGraph(rows[:16], rows[16:])
        self.assertEqual(len(g.links), 2)
        for link in g.links.values():
            self.assertEqual(link.status, "validated")
            self.assertEqual(link.operator.matrix.shape, (1, 1))
            self.assertLess(
                dict(link.errors)["operator"], dict(link.errors)["shuffled"]
            )
        result = g.predict(E[0] + 0.2 * E[4], 2)
        self.assertEqual(result.status, "forecast")
        self.assertFalse(result.execution_permitted)
        self.assertEqual(len(result.path), 3)
        self.assertLess(result.vector[4], -0.1)
        self.assertGreater(result.vector[2], 0.9)
        self.assertIsNone(g.predict(E[2]).vector)
        self.assertIsNone(g.predict(E[0], 3).vector)

    def test_missing_edges_and_held_tamper(self):
        rows = windows()
        valid = tuple(
            Trace(t.group, (t.signals[0], t.signals[2], t.signals[1]))
            for t in rows[16:]
        )
        graph = SpaceGraph(rows[:16], valid)
        self.assertEqual(graph.predict(E[0]).status, "unconfirmed_link")
        self.assertIsNone(graph.predict(E[1]).vector)

    def test_disordered_transitions_or_independent_coordinates(self):
        for world in ("independent", "random_order"):
            f, c, h, _, _ = _data(5791, world)
            g = SpaceGraph(f, c, neighborhood=True, shared=True)
            self.assertTrue(g.links)
            self.assertFalse(
                any(g.predict(row.signals[0]).vector is not None for row in h)
            )

    def test_quadratic_composition_wins_on_unseen_fold(self):
        fit, cal, hold, _, _ = _data(5791, "fold", 4)
        g = SpaceGraph(
            fit, cal, neighborhood=True, shared=True, quadratic=True, consistent=True
        )
        for link in g.links.values():
            self.assertEqual(link.status, "validated_quadratic")
            self.assertLessEqual(link.tail, 0.01)
            errors = dict(link.errors)
            self.assertLess(errors["quadratic"], errors["shuffled_quadratic"])
            with self.assertRaises(ValueError):
                link.quadratic.matrix.setflags(write=True)
        error = [
            np.sum((g.predict(t.signals[0], 2).vector - t.signals[2]) ** 2)
            for t in hold
        ]
        self.assertLess(np.mean(error), 0.03)

    def test_false_linear_gain_rejected_on_independent_contents(self):
        fit, cal, _, _, _ = _data(5413, "independent", 8)
        options = {"neighborhood": True, "shared": True, "quadratic": True}
        before = SpaceGraph(fit, cal, **options)
        after = SpaceGraph(fit, cal, **options, consistent=True)
        (key,) = [k for k, e in before.links.items() if e.status == "validated"]
        edge = after.links[key]
        self.assertEqual(edge.status, "inconsistent_gain")
        self.assertEqual((edge.wins, edge.validation_total), (8, 12))
        self.assertGreater(edge.tail, 0.01)
        self.assertIsNone(after.predict(after.book.spaces[edge.source].center).vector)

    def test_win_filter_requires_independent_support(self):
        from experiments.knowledge_core_unification.hmce.operators import _win_tail

        self.assertEqual(_win_tail(11, 12), 13 / 4096)
        self.assertGreater(_win_tail(10, 12), 0.01)
        self.assertEqual(_win_tail(0, 2000), 1.0)

    def test_seeded_forward_only_replay(self):
        fit, cal, hold, _, _ = _data(5791, "structured", 4)
        g = SpaceGraph(fit, cal, neighborhood=True, shared=True)
        self.assertEqual(len(g.book.spaces), 4)
        self.assertEqual(len(g.links), 4)
        before = g.predict(hold[0].signals[0], 2)
        self.assertLess(np.linalg.norm(before.vector - hold[0].signals[2]), 0.1)
        self.assertEqual(g.predict(E[60]).status, "novel")
        np.testing.assert_array_equal(
            g.predict(hold[0].signals[0], 2).vector, before.vector
        )


class CurrentStreamTests(unittest.TestCase):
    def setUp(self):
        self.k = KnowledgeCore(roles=("frame", "who"))
        self.mem = HMCE(self.k)
        self.stream = self.mem.open_spaces("s", "who")
        self.k.add_anchor("frame", E[6])
        for i in range(3):
            self.k.add_anchor(str(i), E[i])
        self.frames = []
        for i, trace in enumerate(windows(23)):
            ids = tuple(f"{i}/{j}" for j in range(3))
            self.frames.append(ids)
            for j, o in enumerate(ids):
                row(self.k, "s", o, ("frame", str(j)), groups=(f"left{i}", f"right{i}"))
        for i, trace in enumerate(windows(23)):
            for o, v in zip(self.frames[i], trace.signals, strict=True):
                self.mem.annotate("s", o, "who", Profile(confidence=1), signal=v)
        self.stream.extend(tuple(self.frames[:16]))
        self.stream.extend(tuple(self.frames[16:]), calibration=True)

    def test_non_mutating_forecast_and_hypothesis(self):
        digest = self.k.anchors.digest("2")
        c = (cue(self.k, "s", "frame", "frame"),)
        r = self.stream.query_next(c, E[0], steps=2)
        self.assertEqual(r.hypothesis, "2")
        self.assertEqual(r.answer, self.k.query("s", c, "who"))
        self.assertEqual(r.answer.status, "ambiguous")
        self.assertFalse(r.answer.execution_permitted)
        self.assertEqual(self.k.anchors.digest("2"), digest)
        self.assertEqual(self.stream.query_next(c, E[9]).status, "forecast_novel")

    def test_retract_middle_invalidates_whole_window(self):
        self.assertEqual(self.stream.predict(E[0]).status, "forecast")
        o = self.frames[-1][1]
        self.k.observe(Evidence("s", "undo", o, "w0", "left22", 0, "retract"))
        self.assertEqual(self.stream.stale, (self.frames[-1],))
        self.assertEqual(self.stream.predict(E[0]).status, "inconsistent_gain")
        self.assertEqual(self.stream.predict(E[1]).status, "inconsistent_gain")
        self.assertEqual(len(self.stream.links), 2)

    def test_changed_gain_recomputes_even_without_a_source_epoch(self):
        o = self.frames[-1][0]
        self.mem.revise("s", o, "who", expected=0, contradiction=1.0)
        self.assertIsNone(self.stream.predict(E[0]).vector)
        self.mem.revise("s", o, "who", expected=1, contradiction=0.0)
        self.assertIsNotNone(self.stream.predict(E[0]).vector)

    def test_refused_batch_preserves_previous_graph(self):
        initial = self.stream.spaces
        for bad in ((self.frames[0],), (("missing",),), (("same", "same"),), ()):
            with self.assertRaises(ValueError):
                self.stream.extend(bad)
            self.assertIs(self.stream.spaces, initial)
        self.assertEqual(self.stream.diagnostics["windows"], 23)
