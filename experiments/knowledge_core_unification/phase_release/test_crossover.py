import unittest

from crossover import MODES, Panel


class TestCrossover(unittest.TestCase):
    def test_equal_input_opposite_lengths(self):
        a, b = map(Panel, MODES)
        a.validate()
        b.validate()
        for seed in a.SOURCE:
            for wave in range(1, 25):
                for x, y in zip(a.schedule(seed, wave), b.schedule(seed, wave), strict=True):
                    self.assertEqual((x.key, x.prompt, x.answer[0]), (y.key, y.prompt, y.answer[0]))
                    self.assertEqual(len(x.answer)+len(y.answer), 3)
            for x, y in zip(next(a.blocks(MODES[0], seed, False))[-1],
                            next(b.blocks(MODES[1], seed, False))[-1], strict=True):
                self.assertEqual((x.key, x.prompt, x.answer[:1]), (y.key, y.prompt, y.answer[:1]))
                if x.answer:
                    self.assertEqual(len(x.answer)+len(y.answer), 3)
