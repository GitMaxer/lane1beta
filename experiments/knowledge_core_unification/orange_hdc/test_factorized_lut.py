import os,unittest
import numpy as np
from factorized_bipolar import FactorizedBipolar
from factorized_lut import PackedLUT,inverse_trace
@unittest.skipUnless(os.environ.get('ORANGE_FB_BINARY'),'compile exact C++ LUT first')
class LUT(unittest.TestCase):
 def test_exact_extreme(self):
  k=PackedLUT(os.environ['ORANGE_FB_BINARY'])
  for sh in((4096,),(64,64),(16,16,16)):
   for seed in range(4):
    s=FactorizedBipolar(seed,sh,29);r=np.random.default_rng(seed);s.trace=r.integers(-32768,32768,size=sh,dtype=np.int16);s.trace.flat[0]=-32768;s.trace.flat[-1]=32767
    for i in range(4):
     x=(i,17,3);np.testing.assert_array_equal(k.scores(s,x),s.scores(x));self.assertEqual(np.abs(inverse_trace(s,x)).sum(),np.abs(s.trace.astype(np.int32)).sum())
