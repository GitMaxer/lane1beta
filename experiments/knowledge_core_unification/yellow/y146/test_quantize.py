import unittest
import numpy as np
from quantize import encode,top
class TestCodec(unittest.TestCase):
 def test_payload_and_error(self):
  x=np.linspace(-.9,.8,516,dtype=np.float32)
  for m,size in (("fp32",2072),("fp16",1040),("int8",528),("int4",270)):
   q,r=encode(x,m)
   self.assertEqual(r["payload_bytes"],size)
   self.assertGreaterEqual(r["error_bound"],np.linalg.norm(q.astype(np.float64)-x.astype(np.float64)))
   q2,r2=encode(x,m);self.assertEqual(r,r2);np.testing.assert_array_equal(q,q2)
  np.testing.assert_array_equal(encode(x,"fp32")[0],x)
 def test_zero_and_winner(self):
  for mode in ("fp32","fp16","int8","int4"):
   q,r=encode(np.zeros(516,np.float32),mode);self.assertEqual(float(np.linalg.norm(q)),0.)
  w,m=top(np.array([[1.,2.,3.],[4.,4.,3.]]))
  np.testing.assert_array_equal(w,[2,0]);np.testing.assert_array_equal(m,[1.,0.])
if __name__=="__main__":unittest.main()
