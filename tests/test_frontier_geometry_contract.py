import unittest
from dataclasses import asdict
from tools.probes.frontier_geometry_contract import (distance,token_relation,route_dtw,
    summarize_distances,ordering,opposing_margin_bound)

class GeometryContract(unittest.TestCase):
    def test_equal_nonzero(self):
        r=distance((1.,2.),(1.,2.));self.assertTrue(r.exact);self.assertEqual(r.relative_l2,0.)
    def test_direction_independent_of_scale(self):
        r=distance((1.,0.),(2.,0.));self.assertAlmostEqual(r.cosine_distance,0.);self.assertGreater(r.relative_l2,0.)
    def test_opposite(self):
        r=distance((1.,0.),(-1.,0.));self.assertEqual(r.relative_l2,2.);self.assertEqual(r.cosine_distance,2.)
    def test_missing_not_zero(self):
        self.assertFalse(distance(None,(0.,)).available);self.assertIsNone(distance(None,(0.,)).l2)
    def test_zero_direction(self):
        r=distance((0.,),(0.,));self.assertTrue(r.available);self.assertTrue(r.exact);self.assertIsNone(r.relative_l2)
        r=distance((0.,),(1.,));self.assertEqual(r.relative_l2,2.);self.assertIsNone(r.cosine_distance)
    def test_bad_vectors(self):
        for a,b in (((1.,),(1.,2.)),((float('nan'),),(0.,)),((True,),(1.,)),((),())):
            with self.assertRaises(ValueError):distance(a,b)
    def test_bag_preserves_multiplicity(self):
        self.assertTrue(token_relation((1,2,1),(2,1,1))['same_bag'])
        self.assertFalse(token_relation((1,2,1),(2,2,1))['same_bag'])
    def test_same_bag_not_same_sequence(self):
        r=token_relation((1,2),(2,1));self.assertTrue(r['same_bag']);self.assertFalse(r['same_sequence'])
    def test_route_time_warp(self):
        a=((1.,0.),(0.,1.));b=((1.,0.),(1.,0.),(0.,1.));self.assertEqual(route_dtw(a,b)['cost'],0.)
    def test_route_difference(self):
        self.assertEqual(route_dtw(((1.,0.),),((0.,1.),))['cost'],1.)
        self.assertFalse(route_dtw(None,((0.,1.),))['available'])
    def test_route_bad_normalization(self):
        with self.assertRaises(ValueError):route_dtw(((0.,0.),),((0.,1.),))
    def test_summary_denominators(self):
        pairs=[{'kind':'same','layers':{'x':asdict(distance(None,(1.,)))}},
               {'kind':'same','layers':{'x':asdict(distance((0.,),(0.,)))}},
               {'kind':'different','layers':{'x':asdict(distance((1.,),(-1.,)))}}]
        d=summarize_distances(pairs,('x',))['x'];self.assertEqual(d['same']['total'],2)
        self.assertEqual(d['same']['directional'],0);self.assertEqual(d['same']['missing'],1);self.assertEqual(d['different']['median_relative_l2'],2.)
    def test_matched_ordering(self):
        self.assertTrue(ordering(distance((1.,),(1.,)),distance((1.,),(-1.,)))['ordered'])
        self.assertFalse(ordering(distance((1.,),(-1.,)),distance((1.,),(1.,)))['ordered'])
        self.assertFalse(ordering(distance(None,(1.,)),distance((1.,),(1.,)))['available'])
    def test_opposing_margin_bound(self):
        r=opposing_margin_bound((1.,),(-1.,),(2.,),(-2.,));self.assertEqual(r['minimum'],4.);self.assertEqual(r['necessary_ceiling'],4.)
        r=opposing_margin_bound((1.,),(1.,),(1.,),(-1.,));self.assertEqual(r['necessary_ceiling'],0.);self.assertLess(r['minimum'],0.)
    def test_opposing_missing(self):
        self.assertFalse(opposing_margin_bound(None,(1.,),(2.,),(-2.,))['available'])

if __name__=='__main__':unittest.main()
