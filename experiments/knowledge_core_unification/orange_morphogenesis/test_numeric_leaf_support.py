import unittest
from .numeric_leaf_support import threshold,qualify
class TestLeafSupport(unittest.TestCase):
    def test_selective_calibration(self):
        p=threshold([(0.6,.9,1),(.5,.8,1),(.1,.8,0),(.5,.3,0)])
        self.assertTrue(qualify(p,.6,.9));self.assertFalse(qualify(p,.5,.3));self.assertIsNone(threshold([(.9,.9,1)]))
