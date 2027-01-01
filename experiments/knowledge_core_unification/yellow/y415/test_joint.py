import unittest,numpy as np
from .joint import winner,_phase
class Test(unittest.TestCase):
 def test_no_external_context_or_tie(self):
    p={('s','A'):[1,0,0],('s','D'):[0,1,0],('t','A'):[0,0,1]}
    self.assertEqual(winner([0,2,0],p),('s','D'));self.assertIsNone(winner([1,1,0],p));self.assertIsNone(winner([0,0,0],p))
 def test_phase_amplitude_invariance(self):
    np.testing.assert_array_equal(_phase([1,0]),_phase([9,0]));np.testing.assert_array_equal(_phase([0,0]),[0,0])
if __name__=='__main__':unittest.main()
