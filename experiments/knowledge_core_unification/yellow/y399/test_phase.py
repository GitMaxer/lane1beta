import unittest
import numpy as np
from .phase import winner, vector
from ..y381.receipt import pack

class Test(unittest.TestCase):
 def test_winner_abstains_zero_tie_missing(self):
    e=np.eye(2)
    self.assertEqual(winner(e[0],{'a':e[0],'b':e[1]}),'a')
    self.assertIsNone(winner([1,1],{'a':e[0],'b':e[1]}))
    self.assertIsNone(winner([0,0],{'a':e[0],'b':e[1]}))
    self.assertIsNone(winner(e[0],{'a':e[0],'b':[0,0]}))
 def test_explicit_physical_lanes(self):
    src=np.full(128,-1,dtype=np.int32);src[:3]=[0,1,-2]
    raw=np.zeros(128,dtype=np.float32);raw[:3]=[.2,.3,.4]
    r=dict(raw=pack(raw),sources=pack(src,'<i4'),current_events=2)
    np.testing.assert_array_equal(vector(r,'mesh_current')[:3],[raw[0],raw[1],0])
    np.testing.assert_array_equal(vector(r,'mesh_recurrent')[:3],[0,0,raw[2]])
    self.assertEqual(vector(r,'source_tags').sum(),3)
    r['current_events']=1
    with self.assertRaises(ValueError):vector(r,'mesh_all')
    r['current_events']=2;r['sources']['sha256']='x'*64
    with self.assertRaises(ValueError):vector(r,'mesh_all')
if __name__=='__main__':unittest.main()
