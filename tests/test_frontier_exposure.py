import unittest
from collections import Counter

from tools.probes.frontier_exposure import ORDERS, SIZES, WORDS, lessons, lexicon, trials


class TestExposure(unittest.TestCase):
    def test_matched(self):
        for order in ORDERS:
            waves = [lessons(order, w) for w in range(1, 7)]
            self.assertEqual(list(map(len, waves)), list(SIZES))
            self.assertEqual(Counter(sum(waves, [])), {(w, i): 9 for w in WORDS for i in (0, 1)})
            partial = Counter(w for w, _ in sum(waves[:3], []))
            self.assertEqual(partial, dict.fromkeys(WORDS if order == "interleaved" else WORDS[:4],
                                                    8 if order == "interleaved" else 18))

    def test_panel(self):
        self.assertEqual(len(set(t.prompt for t in lexicon())), 18)
        cases = {t.key: t for t in trials()}
        self.assertEqual(len(cases), 64)
        self.assertEqual(sum(t.answer[0] in WORDS[4:] for t in cases.values()), 28)
        for t in cases.values():
            self.assertEqual(cases[t.mate].mate, t.key)
