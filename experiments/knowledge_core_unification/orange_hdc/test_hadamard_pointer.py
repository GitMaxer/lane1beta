import os,unittest
import numpy as np
from hadamard_pointer import WalshBook,fwht,FastWalsh
class Walsh(unittest.TestCase):
 def test_exact_orthogonal_and_scores(self):
  b=WalshBook(5,64,151);rows=b.rows(np.arange(b.vocab)).astype(np.int64);np.testing.assert_array_equal(rows[:64]@rows[:64].T,64*np.eye(64,dtype=np.int64));t=np.arange(-32,32,dtype=np.int16);ref=rows@t.astype(np.int64);np.testing.assert_array_equal(b.scores(t),ref);np.testing.assert_array_equal(fwht(fwht(t.astype(np.int32))),64*t.astype(np.int32));self.assertEqual(b.book_bytes,24)
  if os.environ.get('ORANGE_WALSH_BINARY'):np.testing.assert_array_equal(FastWalsh(os.environ['ORANGE_WALSH_BINARY']).scores(b,t),ref)
 def test_extreme_and_refusal(self):
  b=WalshBook(11,4096,50257);t=np.full(4096,-32768,dtype=np.int16);z=b.scores(t);self.assertEqual(len(z),50257);ids=np.array([0,4095,4096,50256]);np.testing.assert_array_equal(z[ids],b.rows(ids).astype(np.int64)@t.astype(np.int64));
  if os.environ.get('ORANGE_WALSH_BINARY'):np.testing.assert_array_equal(FastWalsh(os.environ['ORANGE_WALSH_BINARY']).scores(b,t),z)
  with self.assertRaises(ValueError):b.scores(np.full(4096,32769,dtype=np.int32))
