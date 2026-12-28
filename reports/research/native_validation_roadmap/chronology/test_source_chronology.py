"""Tiny detached algebra tests; no native model or training."""
import unittest
import numpy as np
from source_chronology import Row,path,merge,grouped,source_lift,state_differences,algebra_controls,describe

class ChronologyTests(unittest.TestCase):
    def test_swap_same_sum_opposite_signed_area(self):
        a,b=[1,0],[0,2]
        p=path([(10,a),(11,b)],2);q=path([(10,b),(11,a)],2)
        np.testing.assert_array_equal(p.total,q.total)
        np.testing.assert_array_equal(p.area,[2.]);np.testing.assert_array_equal(q.area,[-2.])
        self.assertAlmostEqual(describe(dict(whole=p,segments=[p]))["summary"]["normalized_area"],2/9)

    def test_split_merge_and_reversal(self):
        r=np.random.default_rng(42).normal(size=(12,7))
        whole=path(list(enumerate(r)),7)
        a=path(list(enumerate(r[:5])),7);b=path([(i,r[i]) for i in range(5,12)],7)
        m=merge(a,b)
        np.testing.assert_allclose(m.total,whole.total,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(m.area,whole.area,rtol=1e-14,atol=1e-14)
        c=algebra_controls(r)
        self.assertLess(c["reverse_area_sign_error"],1e-12)
        self.assertLess(c["split_merge_area_error"],1e-12)
        self.assertLess(c["repeated_aggregate_area_norm"],1e-12)

    def test_simultaneous_group_no_arbitrary_intratick_area(self):
        a=Row(10,"x",[1.,0.]);b=Row(10,"y",[0.,2.])
        expected=[(10,True)]
        for rows in ([a,b],[b,a]):
            r=source_lift(rows,expected,2)
            np.testing.assert_array_equal(r["whole"].total,[1.,2.])
            np.testing.assert_array_equal(r["whole"].area,[0.])
        with self.assertRaises(ValueError):source_lift([a,a],expected,2)

    def test_missing_tick_never_imputed_or_merged(self):
        rows=[Row(1,"a",[1,0]),Row(3,"a",[0,2])]
        r=source_lift(rows,[(1,True),(2,False),(3,True)],2)
        self.assertIsNone(r["whole"]);self.assertEqual(r["observed"],2)
        self.assertEqual(len(r["segments"]),2)
        self.assertIsNone(describe(r)["summary"])
        with self.assertRaises(ValueError):merge(*r["segments"])
        with self.assertRaises(ValueError):source_lift(rows,[(1,True),(3,True)],2)
        with self.assertRaises(ValueError):source_lift(rows,[(1,True),(2,True),(3,True)],2)
        with self.assertRaises(ValueError):source_lift(rows,[(1,True),(2,False),(3,False)],2)

    def test_observed_zero_separate_from_missing(self):
        rows=[Row(1,"a",[1,0]),Row(2,"a",[0,0]),Row(3,"a",[0,2])]
        r=source_lift(rows,[(1,True),(2,True),(3,True)],2)
        self.assertEqual(r["observed"],3)
        np.testing.assert_array_equal(r["whole"].area,[2])
        z=source_lift([Row(1,"a",[0,0])],[(1,True)],2)
        self.assertIsNone(describe(z)["summary"]["normalized_area"])

    def test_state_differences_not_source_vectors(self):
        rows=[Row(3,"state",[10,10]),Row(4,"state",[11,10]),Row(5,"state",[11,12])]
        cov=[(3,True),(4,True),(5,True)]
        r=state_differences(rows,cov,2)
        self.assertEqual(r["difference_count"],2)
        self.assertEqual(r["whole"].first,4)
        np.testing.assert_array_equal(r["whole"].total,[1,2])
        np.testing.assert_array_equal(r["whole"].area,[2])
        x=source_lift(rows,cov,2)
        self.assertNotEqual(float(x["whole"].area[0]),2)
        gap=state_differences([rows[0],rows[2]],[(3,True),(4,False),(5,True)],2)
        self.assertEqual(gap["difference_count"],0);self.assertIsNone(gap["whole"])

    def test_state_rows_require_one_channel(self):
        with self.assertRaises(ValueError):state_differences([Row(1,"x",[1,2]),Row(2,"y",[3,4])],[(1,True),(2,True)],2)
        with self.assertRaises(ValueError):state_differences([Row(1,"x",[1,2]),Row(1,"y",[3,4])],[(1,True)],2)

    def test_collinear_and_area_collision_not_order_equivalence(self):
        a=path([(1,[1.,0.]),(2,[2.,0.])],2);b=path([(1,[2.,0.]),(2,[1.,0.])],2)
        np.testing.assert_array_equal(a.total,b.total);np.testing.assert_array_equal(a.area,b.area)
        self.assertEqual(float(a.area[0]),0.)

    def test_malformed_and_nonfinite(self):
        for bad in ([np.nan,1],[np.inf,1],[[1,2]],[1],["a","b"],[1+2j,3]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):path([(1,bad)],2)
        with self.assertRaises(ValueError):path([(1,[0,1]),(1,[1,0])],2)
        with self.assertRaises(ValueError):path([(1,[0,1]),(3,[1,0])],2)
        with self.assertRaises(ValueError):grouped([Row(2,"a",[1,0]),Row(1,"a",[0,1])],[(1,True),(2,True)],2)
        with self.assertRaises(ValueError):grouped([],[(1,1)],2)
        with self.assertRaises((ValueError,FloatingPointError)):path([(1,[1e300,0]),(2,[0,1e300])],2)
        with self.assertRaises(ValueError):merge(path([(1,[1,0])],2),path([(2,[0,1])],2,"state_difference"))

if __name__=="__main__":unittest.main(verbosity=2)

