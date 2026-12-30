import unittest
import numpy as np
from witness_quant import pack,unpack,quant
class Quant(unittest.TestCase):
 def test_exact_packed_bits(self):
  for b in(2,4,8):
   m=(1<<(b-1))-1;x=np.arange(-m,m+1,dtype=np.int16);np.testing.assert_array_equal(unpack(pack(x,b),len(x),b),x)
  with self.assertRaises(ValueError):unpack(b'\xff',1,2)
 def test_shared_baseline(self):
  u=np.array([1,0,0,0],dtype=np.float32);x=np.array([1,.01,-.02,.03],dtype=np.float32);g,_=quant(x,4);r,_=quant(x,4,u);self.assertLess(np.linalg.norm(r-x),np.linalg.norm(g-x))
