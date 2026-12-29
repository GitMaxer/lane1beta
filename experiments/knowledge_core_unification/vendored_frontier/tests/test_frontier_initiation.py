import math
import random
import unittest

from tools.probes.frontier_echo import intervene
from tools.probes.frontier_initiation import ARMS, plan
from tools.probes.frontier_initiation_panel import SEEDS, cohort, lessons, lexicon, probes
from tools.probes.frontier_role_index_contract import unit
from tools.probes.frontier_sparse_events import dot


def encode(s):
    def vec(w):
        rng = random.Random(w)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(vec(w) for w in s.split())


BASE = encode("base")[0]


class TestInitiation(unittest.TestCase):
    def test_plan(self):
        for seed in SEEDS[:4]:
            for t in list(probes(seed))[:16]:
                a = {k: plan(BASE, t.prompt, k, encode) for k in ARMS}
                axis = a["axis"].first
                self.assertEqual(axis, intervene(BASE, t.prompt, "axis", encode)[0])
                self.assertEqual(a["dual"].first, intervene(BASE, t.prompt, "dual", encode)[0])
                self.assertEqual(a["start"].first, a["sustain"].later)
                for k, v in a.items():
                    for vec in (v.first, v.later):
                        self.assertAlmostEqual(math.hypot(*vec), math.hypot(*BASE))
                    if k != "stock":
                        self.assertEqual((v.route["source"], v.route["row"]), (t.source, t.row))
                    if k not in ("stock", "dual", "half", "sustain"):
                        self.assertEqual(v.later, axis)
                for k in ("start", "sham", "minus", "scene", "sustain"):
                    self.assertAlmostEqual(dot(unit(a[k].first), unit(axis)), math.cos(math.pi/6))
                self.assertAlmostEqual(a["sham"].common, 0)
                self.assertAlmostEqual(a["start"].common, .5)
                self.assertAlmostEqual(a["minus"].common, -.5)
                self.assertAlmostEqual(a["opposite"].cosine, -math.cos(math.pi/6))
                self.assertAlmostEqual(a["opposite"].common, .5)

    def test_control_and_reversal(self):
        for seed in SEEDS[:4]:
            rows = list(probes(seed))
            for t in rows[16:24]:
                self.assertEqual(plan(BASE, t.prompt, "start", encode).route["row"], t.row)
            for t in rows[24:]+list(lexicon(seed)):
                for arm in ARMS:
                    z = plan(BASE, t.prompt, arm, encode)
                    self.assertEqual(z.first, BASE)
                    self.assertEqual(z.later, BASE)
            for i in range(0, 16, 2):
                opposite = plan(BASE, rows[i].prompt, "opposite", encode)
                peer = plan(BASE, rows[i+1].prompt, "start", encode)
                self.assertLess(math.dist(opposite.first, peer.first), 1e-10)

    def test_design(self):
        for seed in SEEDS:
            self.assertEqual(list(probes(seed)), list(probes(cohort(seed))))
            self.assertEqual(len(set(t.prompt for t in probes(seed))), 27)
            schedule = [w for i in range(1, 4) for w, v in lessons(seed, i)]
            self.assertEqual(len(set(schedule)), 4)
            self.assertTrue(all(schedule.count(w) == 18 for w in schedule))
            cases = {t.key: t for t in probes(seed)}
            for t in cases.values():
                if t.task == "relation":
                    self.assertEqual(cases[t.mate].answer, (t.cue,))
        with self.assertRaises(ValueError):
            plan(BASE, "a", "oracle", encode)
