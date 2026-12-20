import unittest
import numpy as np
from permutation_genesis_34 import strict_graph,control_data

class TestGenesisPermutation(unittest.TestCase):
    def test_strict_correct_and_null(self):
        for null in (False,True):
            s,r,t,rec,y=control_data(3401,null)
            g,a=strict_graph(s,r,rec,y,80,3401)
            self.assertEqual(g,() if null else ((0,1),))
            self.assertEqual(a['tests'],199)
            if not null:self.assertLessEqual(a['permutation_p'][0],.05)
    def test_future_labels_not_used(self):
        s,r,t,rec,y=control_data(3407,False)
        g,a=strict_graph(s,r,rec,y,80,3407)
        y[80:]=1-y[80:];s[int(rec[79,1]):]=0
        self.assertEqual((g,a),strict_graph(s,r,rec,y,80,3407))
