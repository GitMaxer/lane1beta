import unittest,base64,hashlib
import numpy as np
import torch
from projector_capture import pack_chunk
class T(unittest.TestCase):
 def test_exact(self):
  x=torch.arange(516*4096,dtype=torch.float32).reshape(516,4096);d=pack_chunk(x,0,4096);b=base64.b64decode(d["b64"],validate=True)
  self.assertEqual(len(b),516*4096*4);self.assertEqual(d["sha256"],hashlib.sha256(b).hexdigest());self.assertEqual(b,x.numpy().tobytes())
 def test_invalid(self):
  with self.assertRaises(ValueError):pack_chunk(torch.zeros(515,7),0,7)
  with self.assertRaises(ValueError):pack_chunk(torch.zeros(516,4097),0,4097)
  with self.assertRaises(ValueError):pack_chunk(torch.full((516,1),float("nan")),0,1)
if __name__=="__main__":unittest.main()
