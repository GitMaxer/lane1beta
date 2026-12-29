"""Wave72 deterministic footprint coverage, without Torch."""
import unittest
from ziwago.scco.coverage_concentration import select_coverage_prefix,row_distance


class RowCoverage(unittest.TestCase):
    def test_seed_all_rows_before_filling(self):
        rows=[(0,0,0,.4,.4),(0,0,1,.4,.4),(0,1,0,.1,.1),(1,0,0,.05,.05),(1,1,0,.9,.9)]
        base={(0,0):.2,(0,1):.1,(1,0):.05}
        picked,mass=select_coverage_prefix(rows,base,.3)
        self.assertEqual({r[:2] for r in picked},set(base))
        self.assertEqual(len(picked),3)
        self.assertAlmostEqual(mass,.55)
        self.assertEqual(select_coverage_prefix(reversed(rows),base,.3),(picked,mass))
    def test_fills_smallest_relative_headroom(self):
        rows=[(0,0,0,.2,.2),(0,0,1,.2,.2),(0,1,0,.1,.1),(0,1,1,.1,.1)]
        chosen,mass=select_coverage_prefix(rows,{(0,0):.1,(0,1):.2},.35)
        self.assertEqual(chosen[-1],rows[-1])
        self.assertAlmostEqual(mass,.4)
    def test_missing_and_zero_rows(self):
        self.assertEqual(select_coverage_prefix([(0,0,0,.1,.1)],{(0,0):.1,(0,1):.1},.1),([],0.))
        self.assertEqual(select_coverage_prefix([],{(0,0):.1},0.),([],0.))
    def test_distance_normalized(self):
        a={(0,0):1.,(0,1):1.}
        self.assertEqual(row_distance(a,{(0,0):2.,(0,1):2.}),0.)
        self.assertEqual(row_distance(a,{(0,0):1.}),.5)
        self.assertEqual(row_distance(a,{}),1.)
        self.assertEqual(row_distance({},{}),0.)
    def test_reject_bad_candidates(self):
        with self.assertRaises(ValueError):
            select_coverage_prefix([(0,0,0,.1,.1)]*2,{(0,0):.1},.1)
        with self.assertRaises(ValueError):
            select_coverage_prefix([(0,0,0,0.,.1)],{(0,0):.1},.1)
