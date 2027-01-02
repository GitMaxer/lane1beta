import unittest,numpy as np
from phase_witness import cross_phase_teacher
class Witness(unittest.TestCase):
 def test_two_and_exclude(self):
  p={1:(np.array([1,1,1],bool),np.zeros(3,bool)),2:(np.array([1,0,1],bool),np.zeros(3,bool)),7:(np.zeros(3,bool),np.array([0,0,1],bool)),22:(np.array([0,0,1],bool),np.zeros(3,bool))}
  np.testing.assert_equal(cross_phase_teacher(p,7,3),[1,0,1])
  np.testing.assert_equal(cross_phase_teacher(p,1,3),[0,0,0])
 def test_single_phase_not_teacher(self):
  np.testing.assert_equal(cross_phase_teacher({1:(np.array([True]),np.array([False]))},7,1),[0])
