"""Regression cases for evidence isolation, structural edits and analogy."""

from __future__ import annotations

import unittest

import numpy as np
from knowledge_core import Evidence, KnowledgeCore
from test_knowledge_core import row

from experiments.knowledge_core_unification.hmce import (
    HMCE,
    EvolvingGraph,
    Profile,
    Trace,
)
from experiments.knowledge_core_unification.hmce.evolution_probe import _world


class EditTests(unittest.TestCase):
    def test_select_only_on_independent_source_windows(self):
        fit, cal, review, _, _, _ = _world(6011, "split")
        base = EvolvingGraph(fit, cal)
        self.assertIs(base.book, base.initial)
        self.assertFalse(base.concepts)
        self.assertFalse(base.trials)
        for extra in (fit[:1], cal[:1], (Trace("alias", (cal[0].signals[1],)),)):
            with self.assertRaises(ValueError):
                EvolvingGraph(fit, cal, extra)
        with self.assertRaises(ValueError):
            EvolvingGraph(fit, cal, review, revise=1)

    def test_split_decision_reads_only_the_present(self):
        fit, cal, review, hold, _, _ = _world(6011, "split")
        graph = EvolvingGraph(fit, cal, review)
        (edit,) = [t for t in graph.trials if t.status == "accepted"]
        self.assertEqual(edit.kind, "split")
        self.assertEqual((len(graph.initial.spaces), len(graph.book.spaces)), (3, 4))
        self.assertEqual(
            set(edit.children), {graph.locate(t.signals[0]).key for t in hold}
        )
        for t in hold[:10]:
            x, y = t.signals
            p = graph.predict(x)
            self.assertFalse(p.execution_permitted)
            self.assertLess(np.linalg.norm(p.vector - y), 0.03)
        self.assertFalse(
            EvolvingGraph(fit, cal, review[:5]).trials[0].status == "accepted"
        )

    def test_split_refused_when_future_label_is_unpredictable(self):
        fit, cal, review, _, _, _ = _world(6011, "unpredictable")
        g = EvolvingGraph(fit, cal, review)
        self.assertTrue(g.trials)
        self.assertIs(g.book, g.initial)

    def test_union_learns_new_map_and_retains_second_step(self):
        fit, cal, review, hold, _, _ = _world(6203, "merge")
        g = EvolvingGraph(fit, cal, review)
        self.assertEqual(
            [t.kind for t in g.trials if t.status == "accepted"], ["merge"]
        )
        self.assertEqual((len(g.initial.spaces), len(g.book.spaces)), (4, 3))
        self.assertTrue(any(e.status == "validated_ambient" for e in g.links.values()))
        self.assertTrue(
            all(g.predict(t.signals[0], 2).vector is not None for t in hold)
        )
        first = next(iter(g.book.spaces.values()))
        with self.assertRaises(ValueError):
            first.center.setflags(write=True)

    def test_no_union_if_successors_disagree(self):
        fit, cal, review, _, _, _ = _world(6203, "conflict")
        g = EvolvingGraph(fit, cal, review)
        self.assertTrue(
            any(t.kind == "merge" and t.status == "retention" for t in g.trials)
        )
        self.assertFalse(
            any(t.kind == "merge" and t.status == "accepted" for t in g.trials)
        )


class ConceptTests(unittest.TestCase):
    def test_transfer_between_distinct_spaces_with_no_shared_address(self):
        fit, cal, review, hold, _, cases = _world(6011, "shared")
        g = EvolvingGraph(fit, cal, review)
        self.assertEqual([len(c.members) for c in g.concepts], [3, 3])
        self.assertEqual(len(g.book.spaces), 14)
        (src,) = g.transfers
        op = g.transfers[src]
        self.assertNotIn(src, op.concept.members)
        self.assertEqual(op.support, 6)
        self.assertEqual(g.links[src, op.target].status, "insufficient_support")
        with self.assertRaises(ValueError):
            op.concept.matrix.setflags(write=True)
        for t, c in zip(hold, cases, strict=True):
            if c == 6:
                p = g.predict(t.signals[0])
                self.assertEqual(p.path, (src, op.target))
                self.assertLess(np.linalg.norm(p.vector - t.signals[1]), 0.02)
                self.assertIsNone(g.predict(t.signals[0], steps=2).vector)
                self.assertIsNone(g.predict(t.signals[1]).vector)

    def test_wrong_rule_is_not_forced_onto_new_pair(self):
        for world in ("unseen", "unique", "random"):
            fit, cal, review, _, _, _ = _world(6011, world)
            g = EvolvingGraph(fit, cal, review, revise=False)
            self.assertFalse(g.transfers)
            self.assertEqual(len(g.concepts), 2 if world == "unseen" else 0)

    def test_separate_review_can_veto_analogy(self):
        fit, cal, review, _, _, _ = _world(6011, "shared")
        g = EvolvingGraph(fit, cal, review, revise=False)
        replaced = tuple(
            Trace(t.group, (t.signals[0], -t.signals[1]))
            if g.locate(t.signals[0]).key in g.transfers
            else t
            for t in review
        )
        after = EvolvingGraph(fit, cal, replaced, revise=False)
        self.assertFalse(after.transfers)
        self.assertIn("failed_review", after.rejected.values())


class StreamRevisionTests(unittest.TestCase):
    def test_retraction_rebuilds_partition_and_old_forecast_is_not_evidence(self):
        fit, cal, review, hold, _, _ = _world(6011, "split")
        core = KnowledgeCore(roles=("frame", "who"))
        mem = HMCE(core)
        stream = mem.open_spaces("s", "who")
        core.add_anchor("frame", np.eye(64)[0])
        core.add_anchor("id", np.eye(64)[1])
        batches = []
        for part in (fit, cal, review[:6]):
            windows = []
            for trace in part:
                ids = tuple(f"{trace.group}/{j}" for j in range(2))
                windows.append(ids)
                for event in ids:
                    row(
                        core,
                        "s",
                        event,
                        ("frame", "id"),
                        groups=("a" + trace.group, "b" + trace.group),
                    )
            batches.append(tuple(windows))
        for part, batch in zip((fit, cal, review[:6]), batches, strict=True):
            for trace, events in zip(part, batch, strict=True):
                for event, x in zip(events, trace.signals, strict=True):
                    mem.annotate("s", event, "who", Profile(confidence=1), signal=x)
        stream.extend(batches[0])
        stream.extend(batches[1], calibration=True)
        with self.assertRaises(ValueError):
            stream.extend(batches[2], calibration=True, selection=True)
        self.assertFalse(stream.trials)
        stream.extend(batches[2], selection=True)
        self.assertEqual(len(stream.spaces), 4)
        x = hold[0].signals[0]
        self.assertFalse(stream.predict(x).execution_permitted)
        core.observe(
            Evidence(
                "s", "undo", batches[2][0][0], "w0", "a" + review[0].group, 0, "retract"
            )
        )
        self.assertEqual(stream.stale, (batches[2][0],))
        self.assertEqual(len(stream.spaces), 3)
        self.assertIsNone(stream.predict(x).vector)
        self.assertEqual(stream.diagnostics["stale"], 1)


class FrameTests(unittest.TestCase):
    def test_change_of_frame_requires_an_invariant(self):
        fit, cal, review, hold, _, cases = _world(6311, "rotated")
        g = EvolvingGraph(fit, cal, review)
        self.assertFalse(g.concepts)
        self.assertEqual(len(g.rotation_classes), 2)
        self.assertEqual(len(g.transfers), 1)
        (op,) = g.transfers.values()
        self.assertEqual(op.support, 6)
        self.assertEqual(len(op.rotation_class.members), 3)
        with self.assertRaises(ValueError):
            op.rotation_class.cosines.setflags(write=True)
        for t, c in zip(hold, cases, strict=True):
            if c == 6:
                p = g.predict(t.signals[0])
                self.assertLess(np.linalg.norm(p.vector - t.signals[1]), 0.04)
                self.assertFalse(p.execution_permitted)

    def test_similar_but_distinct_spectra(self):
        fit, cal, review, *_ = _world(6353, "unique")
        loose = EvolvingGraph(fit, cal, review, stable=False)
        stable = EvolvingGraph(fit, cal, review)
        self.assertEqual(len(loose.rotation_classes), 1)
        self.assertFalse(stable.rotation_classes)
        self.assertFalse(stable.transfers)

    def test_novel_law_or_scaling_do_not_inherit_a_map(self):
        for world in ("rotated_unseen", "stretch"):
            fit, cal, review, *_ = _world(6311, world)
            g = EvolvingGraph(fit, cal, review)
            self.assertFalse(g.transfers)

    def test_insufficient_orientation_information_refused(self):
        from experiments.knowledge_core_unification.hmce.operators import _pairs
        from experiments.knowledge_core_unification.hmce.rotations import _align

        fit, cal, review, *_ = _world(6311, "rotated")
        g = EvolvingGraph(fit, cal, review)
        (key,) = g.transfers
        rows = _pairs(g.book, fit)[key]
        self.assertFalse(_align(rows[:-1], rows[0].target, complete=True))
        self.assertEqual(len(_align(rows, rows[0].target, complete=True)), 3)
