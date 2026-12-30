import unittest,numpy as np
from layout_probe import *
class LayoutProbe(unittest.TestCase):
 def test_source_disjoint(self):
  r=[make(5603,16,s)for s in range(3)]
  self.assertTrue(set(x[0].source_id for x in r[0]).isdisjoint(x[0].source_id for x in r[1]))
  self.assertTrue(set(x[1] for x in r[1] if x[1]>=16).isdisjoint(x[1] for x in r[2]if x[1]>=16))
 def test_fixed64(self):
  self.assertTrue(all(sum(x)==64 for x in LAYOUTS))
  x=TypedAtlas64(5603,Layout(*LAYOUTS[0])).encode(make(5603,4,0)[0][0],variant='fixed').typed;self.assertEqual(x.shape,(64,))
 def test_cal_refuses(self):
  raw=[make(5603,16,s)for s in range(3)];r=data(5603,16,LAYOUTS[2],raw)
  for q in r['noise'].values():self.assertEqual(q['cal']['accepted_unknown']+q['cal']['accepted_wrong_known'],0)
if __name__=='__main__':unittest.main(verbosity=2)
