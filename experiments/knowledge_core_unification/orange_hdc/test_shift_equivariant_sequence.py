import unittest
import numpy as np
from shift_equivariant_sequence import SequenceSketch,edit_distances
class Temporal(unittest.TestCase):
 def test_shift_and_correlation(self):
  e=SequenceSketch(7,1024,16,3);x=[1,3,7,9];a=e.encode(x);b=e.encode(x,3);np.testing.assert_allclose(e.shift(a,3),b,atol=2e-6,rtol=0);m=e.matrix([x,x[::-1],[3,2,1,1]]);self.assertEqual(int(e.scores(m,x,2).argmax()),0)
  u=e.normalize(e.encode([3]));v=e.normalize(e.encode([3],1));self.assertGreater(float(np.real(np.vdot(u,v))),.5)
 def test_edit(self):self.assertEqual(edit_distances(np.array([[1,2,3],[3,2,1],[0,2,3]]),[1,2,3]).tolist(),[0,2,1])
