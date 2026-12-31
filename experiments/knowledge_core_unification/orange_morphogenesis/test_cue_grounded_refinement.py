import unittest,numpy as np
from .cue_grounded_refinement import refine
class TestCueGrounded(unittest.TestCase):
    def test_physical_gate_blocks_lexical_only_split(self):
        x=np.repeat([[1.,0.],[0.,1.]],8,axis=0);q=np.repeat([[1.,0.],[0.,1.]],4,axis=0);y=x.copy();z=q.copy()
        p,ch,_=refine(x,y,q,z,9);self.assertEqual(ch['k'],2)
        p,ch,_=refine(x,np.ones_like(y),q,np.ones_like(z),9);self.assertIsNone(ch)
