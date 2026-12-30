import os,unittest,numpy as np
from packed_quadrature import PackedQ4,accum
from packed_quad_native import NativePackedQ4
@unittest.skipUnless(os.environ.get('ORANGE_Q4_BINARY'),'compile explicit native test binary first')
class NativeQ4Tests(unittest.TestCase):
 def test_exact(self):
  rng=np.random.default_rng(42)
  for d in(1,63,64,65,257,516):
   book=rng.integers(0,4,(57,d),dtype=np.uint8);keys=rng.integers(0,4,(31,d),dtype=np.uint8);p=NativePackedQ4(book,os.environ['ORANGE_Q4_BINARY']);ref=PackedQ4(book);u,v=accum(keys,book[:31])
   for k in keys[:10]:self.assertTrue(np.array_equal(ref.score(u,v,k),p.score(u,v,k)))
   z=np.zeros(d,dtype=np.int16);self.assertTrue(np.array_equal(p.score(z,z,keys[0]),np.zeros(len(book),dtype=np.int64)))
if __name__=='__main__':unittest.main()
