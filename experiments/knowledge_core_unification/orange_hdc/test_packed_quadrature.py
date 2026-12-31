import unittest,numpy as np
from packed_quadrature import *
class Q4Tests(unittest.TestCase):
 def test_binding(self):
  r=np.random.default_rng(77);a=r.integers(0,4,(512,17));b=r.integers(0,4,a.shape)
  self.assertTrue(np.array_equal(unbind(bind(a,b),b),a))
 def test_exact(self):
  r=np.random.default_rng(11);lut=np.array([1,1j,-1,-1j],dtype=np.complex64)
  for d in(1,63,64,65,257,1024):
   book=r.integers(0,4,(31,d));keys=r.integers(0,4,(77,d));val=r.integers(0,4,keys.shape);u,v=accum(keys,val);p=PackedQ4(book);z=lut[bind(keys,val)].sum(0)
   self.assertEqual(p.nbytes,2*31*((d+63)//64)*8)
   for k in keys[:7]:
    a,b=decode(u,v,k);truth=(U[book].astype(np.int32)@a+V[book].astype(np.int32)@b)//2
    cart=(lut[book].conj()@(z*lut[k].conj())).real
    self.assertTrue(np.array_equal(p.score(u,v,k),truth));self.assertTrue(np.array_equal(truth,cart))
 def test_limits(self):
  with self.assertRaises(ValueError):accum(np.zeros((32768,1),dtype=np.uint8),np.zeros((32768,1),dtype=np.uint8))
  with self.assertRaises(ValueError):bind(np.array([-1]),np.array([3]))
if __name__=='__main__':unittest.main()
