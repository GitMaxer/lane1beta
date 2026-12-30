import os,unittest
import numpy as np
from banked_bipolar import BankedBipolar
from progressive_bank_read import query,MODES
from factorized_lut import PackedLUT
class Cascade(unittest.TestCase):
 def test_no_negative_release(self):
  s=BankedBipolar(5,((32,32),)*4,16);x=(1,3);s.insert(x,0,9)
  for mode in MODES:
   q=query(s,x,0,mode);self.assertEqual(q.pointer,9);self.assertLessEqual(q.attempts,3);self.assertEqual(query(s,x,1,mode).status,'unqualified');self.assertEqual(query(s,(2,3),0,mode).reads,0)
  q=query(s,x,0,'progressive');self.assertEqual(q.reads,1);self.assertEqual(q.attempts,1)
 def test_progressive_skip_fails(self):
  s=BankedBipolar(6,((32,32),)*4,8);x=(1,3);s.insert(x,0,7)
  # Synthetic bank logits for test only: the false candidate stays highest after first two banks.
  a=np.array([9,8,7,6,5,4,3,0],dtype=np.int32);b=np.array([0,0,0,0,0,0,0,10],dtype=np.int32)
  def fake(bank,path):return b if bank is s.banks[-1]else a
  q=query(s,x,0,'progressive',fake);self.assertEqual(q.rejected,(0,1,2));self.assertEqual(q.attempts,3);self.assertIsNone(q.pointer)
 @unittest.skipUnless(os.environ.get('ORANGE_FB_BINARY'),'compile LUT')
 def test_packed_scores_exact(self):
  s=BankedBipolar(8,((32,32),)*4,16);r=np.random.default_rng(2);k=PackedLUT(os.environ['ORANGE_FB_BINARY'])
  for b in s.banks:
   b.trace=r.integers(-30000,30000,size=b.shape,dtype=np.int16);np.testing.assert_array_equal(k.scores(b,(1,2)),b.scores((1,2)))
