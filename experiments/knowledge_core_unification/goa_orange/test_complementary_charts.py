"""Empirical complementary-chart benchmark row-space and dependency controls."""
import unittest
import numpy as np
from .benchmark_complementary_charts import SplitChart,independent,fused_diagnostics,fit_chart
from .reduced_rank_interspace import RankMap

def chart(q,g,cal):
    q=np.asarray(q,float).reshape((-1,3))
    return SplitChart(RankMap(q.T,q,np.zeros(3),"ridge",len(q),0.),frozenset(g),frozenset(cal),
                      np.zeros(len(cal)),0.)

class ComplementaryChartTests(unittest.TestCase):
    def test_exact_complementary_rows_unknown_complement(self):
        a,b=chart([[1,0,0]],range(3),range(3,6)),chart([[0,1,0]],range(6,9),range(9,12))
        self.assertTrue(independent((a,b),range(12,15),range(15,18)))
        X=np.array([[.2,.3,999.],[.4,.1,-999.]])
        Y=X.copy();origin=np.zeros(3)
        f=fused_diagnostics((a,b),X,Y,origin)
        self.assertEqual(f["rank"],2);self.assertEqual(f["unknown_rank"],1)
        np.testing.assert_array_equal(f["error"],np.zeros(2))
        np.testing.assert_array_equal(f["fill"][:,2],np.zeros(2))
        self.assertLess(f["coverage"],1e-5)

    def test_duplicate_support_and_cal_dependency(self):
        a=chart([[1,0,0]],range(3),range(3,6))
        b=chart([[0,1,0]],range(6,9),range(9,12))
        self.assertFalse(independent((a,a),range(12,15),range(15,18)))
        self.assertFalse(independent((a,b),range(3,6),range(15,18)))
        self.assertFalse(independent((a,b),range(12,15),range(7,10)))
        self.assertFalse(independent((a,b),range(12,15),range(13,16)))

    def test_near_duplicate_axes_do_not_create_rank(self):
        a=chart([[1,0,0]],range(3),range(3,6))
        q=np.array([[1.,.001,0.]]);q/=np.linalg.norm(q)
        b=chart(q,range(6,9),range(9,12))
        X=np.eye(3);f=fused_diagnostics((a,b),X,X,np.zeros(3))
        self.assertEqual(f["rank"],1)
        self.assertEqual(f["unknown_rank"],2)

    def test_fit_requires_independent_cal(self):
        X=np.eye(3);g=np.arange(3)
        with self.assertRaises(ValueError):fit_chart(X,X,g,X,X,g,1)

    def test_rank_zero_no_claim(self):
        a=chart([],range(3),range(3,6));b=chart([],range(6,9),range(9,12))
        X=np.eye(3);f=fused_diagnostics((a,b),X,X,np.zeros(3))
        self.assertEqual(f["rank"],0)
        self.assertTrue(np.isinf(f["error"]).all())
