"""Check the replication substitutions independently of the training controller."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import probes
from tools.probes import frontier_continuation as first
from tools.probes import frontier_continuation_transfer as other
from tools.probes.frontier_episode_panel import evidence, schedule
from tools.probes.frontier_role_space_panel import WORDS


class TestReplication(unittest.TestCase):
    def test_dummy_reference_scope(self):
        from contextlib import contextmanager
        import sys

        @contextmanager
        def hook(obj, name, value):
            with patch.object(obj, name, value):
                yield

        observer = SimpleNamespace(WORDS=("black",))
        capture = SimpleNamespace(WORDS=WORDS, observer=observer, schedule=schedule, evidence=evidence)

        def check(*args):
            self.assertIn(observer.WORDS[0], capture.WORDS)
            self.assertTrue(set(observer.WORDS).isdisjoint(WORDS))
            self.assertEqual(len(list(first.blocks())), 8)

        api = SimpleNamespace(capture=capture, study=first, run=check)
        with patch.object(probes, "frontier_continuation_native", api, create=True), \
                patch.dict(sys.modules, {"tools.probes.frontier_geometry_native": SimpleNamespace(hook=hook)}):
            other.run(None, 1913, "reference")
        self.assertEqual(observer.WORDS, ("black",))
        self.assertEqual(capture.WORDS, WORDS)

    def test_isomorphic(self):
        self.assertTrue(set(WORDS).isdisjoint(other.WORDS))
        self.assertTrue(set(first.SEEDS).isdisjoint(other.SEEDS))
        facts = list(other.evidence())
        self.assertEqual(len(facts), 15)
        self.assertEqual([k for k, _ in facts], [k for k, _ in evidence()])
        self.assertEqual(facts[0][1], ("North", "Alice", "blue", "car"))
        self.assertEqual(facts[3][1], ("South", "Alice", "green", "door"))
        for old, new in zip(first.blocks(), other.blocks(), strict=True):
            self.assertEqual(old[:2], new[:2])
            for a, b in zip(old[2], new[2], strict=True):
                self.assertEqual((a.key, a.task, a.row), (b.key, b.task, b.row))
                self.assertFalse(other.PATTERN.search(b.prompt))
                if b.task in ("relation", "two"):
                    self.assertEqual(b.answer[0], facts[b.row][1][1+int(b.key[-1])])
                    self.assertEqual(b.cue, facts[b.row][1][1+int(b.source)])
                    if b.task == "two":
                        self.assertEqual(b.answer[1], b.cue)

    def test_training_disjoint(self):
        tested = {t.answer for b, _, ts in other.blocks() if b == "bound" for t in ts if t.task == "two"}
        self.assertEqual(len(tested), 18)
        for w in range(1, 11):
            a, b = schedule(w), other.schedule(w)
            self.assertEqual([t.key for t in a], [t.key for t in b])
            self.assertFalse(tested.intersection(t.answer for t in b))
            self.assertEqual(set(other.WORDS), {t.answer[0] for t in b})
            for t in b:
                self.assertEqual(t.prompt, "Echo "+" then ".join(t.answer)+".")
