"""Held-edge scope and directed path composition contract."""
import unittest
import numpy as np

from .benchmark_hapt_cross_space import EDGES,SEEDS,fold,path_for,Model,chain,angles,threshold_summary


class HaptCrossSpaceTests(unittest.TestCase):
    def test_explicit_two_edge_paths_never_include_held_edge(self):
        for target,(a,c) in EDGES.items():
            first,second=path_for(target)
            self.assertNotIn(target,(first,second))
            self.assertEqual(EDGES[first][0],a)
            self.assertEqual(EDGES[first][1],EDGES[second][0])
            self.assertEqual(EDGES[second][1],c)

    def test_order_and_participant_disjoint_folds(self):
        A=np.array([[0,1,0],[-1,0,0],[0,0,1.]],float)
        B=np.array([[1,0,0],[0,0,1],[0,-1,0.]],float)
        x=np.array([[1.,0,0]])
        ma,mb=Model("a",A,np.zeros(3)),Model("b",B,np.zeros(3))
        np.testing.assert_array_equal(chain((ma,mb),x),x@A@B)
        self.assertFalse(np.array_equal(chain((ma,mb),x),chain((mb,ma),x)))
        for s in SEEDS:
            f,c,h=fold(tuple(range(29)),s)
            self.assertEqual((len(f),len(c),len(h)),(12,7,10))
            self.assertFalse(set(f)&set(c)|set(f)&set(h)|set(c)&set(h))

    def test_component_only_is_not_edge_qualification(self):
        s=threshold_summary(np.array([20.,50.]),np.array([10.,70.]),
                            usable=True,component_cal=np.array([5.,8.]))
        self.assertTrue(s["30"]["component_qualified"])
        self.assertFalse(s["30"]["cal_qualified"])
        self.assertEqual(s["30"]["held_correct"],1)
        self.assertEqual(angles([[float("nan"),0,0]],[[1,0,0]])[0],180.)


if __name__=="__main__":
    unittest.main()
