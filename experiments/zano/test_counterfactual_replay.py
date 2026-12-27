import unittest
import copy
from adaptive_mesh import Mesh
from counterfactual_replay import evaluate

class Tests(unittest.TestCase):
    def test_isolation_and_gain(self):
        m=Mesh(2,[(0,1,3,.2)])
        before=copy.deepcopy(m.__dict__)
        best,base,loss=evaluate(m,[(.8,)],[[1.,0.]]*100,[[.5,.4]]*100,0.)
        self.assertEqual(m.__dict__,before)
        self.assertEqual(best,(.8,))
        self.assertLess(loss,base)
    def test_reject(self):
        m=Mesh(2,[(0,1,3,.2)])
        best,base,loss=evaluate(m,[(.8,)],[[0.,0.]]*10,[[0.,0.]]*10)
        self.assertEqual(best,(.2,))
        self.assertEqual(base,loss)
