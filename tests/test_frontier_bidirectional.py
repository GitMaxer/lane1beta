"""Contract tests only. Native outcomes come from the separate CPU workflow."""
import math
import random
import unittest
from collections import Counter
from functools import lru_cache

from tools.probes.frontier_bidirectional import ARMS, apply, compile_scene
from tools.probes.frontier_bidirectional_panel import NEGATIVES, PHASES, lexical, panel, schedule
from tools.probes.frontier_factor import apply as previous
from tools.probes.frontier_sparse_events import split_frame


@lru_cache(None)
def encode(text):
    def vec(word):
        rng = random.Random(word)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(vec(word) for word in text.split())


BASE = encode("base")[0]


class TestBidirectional(unittest.TestCase):
    def test_symmetric_lookup(self):
        for trial in panel("expanded"):
            _, info = apply(BASE, trial.prompt, "dual", encode)
            self.assertEqual(info["source"], trial.source)
            self.assertEqual(info["row"], trial.expected_row)
            self.assertEqual(info["status"], "addressed")

    def test_legacy_forward(self):
        for trial in panel("expanded"):
            if trial.source == "left":
                self.assertEqual(apply(BASE, trial.prompt, "dual", encode)[0],
                                 previous(BASE, trial.prompt, "factor", encode)[0])
            else:
                self.assertEqual(apply(BASE, trial.prompt, "query", encode)[0],
                                 previous(BASE, trial.prompt, "factor", encode)[0])

    def test_signed_norms(self):
        for t in panel("expanded"):
            q, _ = apply(BASE, t.prompt, "query", encode)
            r, i = apply(BASE, t.prompt, "dual", encode)
            s, j = apply(BASE, t.prompt, "flipped", encode)
            self.assertEqual(i, j)
            self.assertAlmostEqual(i["delivered"], i["budget"])
            self.assertAlmostEqual(math.hypot(*r.vector), math.hypot(*BASE))
            self.assertLessEqual(r.residual_norm, .5)
            self.assertAlmostEqual(r.residual_norm**2+s.residual_norm**2,
                                   2*(q.residual_norm**2+(.25*i["budget"])**2))
            self.assertNotEqual(r.vector, s.vector)

    def test_same_scene_both_directions(self):
        trials = {t.key: t for t in panel("expanded")}
        self.assertEqual(len(trials), 64)
        self.assertEqual(len(list(panel("small"))), 16)
        for t in trials.values():
            other = trials[t.mate]
            self.assertEqual(other.mate, t.key)
            self.assertEqual(other.expected_row, t.expected_row)
            self.assertNotEqual(t.source, other.source)
            self.assertEqual(split_frame(t.prompt)[0], split_frame(other.prompt)[0])
            self.assertNotEqual(t.target, t.foil)

    def test_scene_read(self):
        trial = next(panel("small"))
        scene = compile_scene(split_frame(trial.prompt)[0], encode)
        for source in ("left", "right"):
            a, x, _ = scene.read(source, 0)
            b, y, _ = scene.read(source, 1)
            self.assertEqual(x, tuple(-v for v in y))
            self.assertEqual(a, tuple(-v for v in b))
        with self.assertRaises(ValueError):
            scene.read("other", 0)

    def test_no_forced_choice(self):
        for prompt in NEGATIVES.values():
            r, info = apply(BASE, prompt, "dual", encode)
            self.assertNotEqual(info["status"], "addressed")
            self.assertEqual(r, apply(BASE, prompt, "query", encode)[0])

    def test_zero_discrimination(self):
        x = lambda text: (BASE,)
        prompt = next(panel("small")).prompt
        self.assertEqual(apply(BASE, prompt, "dual", x)[1]["status"], "ambiguous")

    def test_lexical_isolation(self):
        for phase, words in PHASES.items():
            tally = Counter(x for i in range(1, 4) for x in schedule(phase, i))
            self.assertEqual(set(tally.values()), {9 if phase == "small" else 6})
            for word in words:
                self.assertEqual(tally[word, 2], 0)
                for variant in range(3):
                    for arm in ARMS:
                        self.assertFalse(apply(BASE, lexical(word, variant), arm, None)[0].applied)
        with self.assertRaises(ValueError):
            apply(BASE, "Bad", "teacher", None)
