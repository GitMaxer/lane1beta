"""Deterministic pure ranking contracts, independent of Torch."""
import unittest
from ziwago.scco.replay_concentration import select_prefix


class ConcentrationRank(unittest.TestCase):
    def test_rank_capacity_then_stable_coordinates(self):
        rows=[(1,0,0,.2,.3),(0,1,1,.1,.3),(0,0,1,.15,.4),(0,1,0,.2,.3)]
        chosen,mass=select_prefix(rows,.3)
        self.assertEqual(chosen,[(0,0,1,.15,.4),(0,1,0,.2,.3)])
        self.assertAlmostEqual(mass,.35)
        self.assertEqual(select_prefix(reversed(rows),.3),(chosen,mass))
    def test_zero_and_limited_capacity(self):
        row=(0,0,0,.1,.2)
        self.assertEqual(select_prefix([row],0.),([],0.))
        self.assertEqual(select_prefix([row],.2),([row],.1))
    def test_invalid_inputs(self):
        for rows,target in (([(0,0,0,0.,1.)],.1), ([(0,0,0,1.,float("nan"))],.1),
                            ([(0,0,0,.2,.1)]*2,.1),([],float("inf")),([],-1.)):
            with self.assertRaises(ValueError):
                select_prefix(rows,target)
