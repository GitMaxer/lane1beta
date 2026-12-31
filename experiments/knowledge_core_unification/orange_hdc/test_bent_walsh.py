import os,unittest
import numpy as np
from bent_walsh import make,exact_spectra,multiplication_table,mul
from hadamard_pointer import FastWalsh
class Bent(unittest.TestCase):
 def test_field_and_mub(self):
  for m in range(2,8):multiplication_table(m)
  b,r=make(5,64,256);self.assertEqual(exact_spectra(b),6*64);x=b.rows(np.arange(256)).astype(np.int32);np.testing.assert_array_equal(x[:64]@x[:64].T,64*np.eye(64,dtype=np.int32));self.assertTrue(np.all(abs(x[:64]@x[64:128].T)==8));a,_=make(5,64,256);np.testing.assert_array_equal(a.masks,b.masks)
 def test_full_vocab_scorer(self):
  b,_=make(7,4096,50257);self.assertEqual(exact_spectra(b),78*4096);t=np.random.default_rng(42).integers(-32768,32768,4096,dtype=np.int16);z=b.scores(t);ids=np.array([0,4095,4096,50256]);np.testing.assert_array_equal(z[ids],b.rows(ids).astype(np.int64)@t.astype(np.int64))
  if os.environ.get('ORANGE_WALSH_BINARY'):np.testing.assert_array_equal(FastWalsh(os.environ['ORANGE_WALSH_BINARY']).scores(b,t),z)
