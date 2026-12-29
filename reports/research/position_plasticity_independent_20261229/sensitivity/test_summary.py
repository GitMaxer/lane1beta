import unittest
from summary import secant,decompose
class TestSensitivity(unittest.TestCase):
 def test_linear(self):
  r=secant([dict(fresh=True,margin=x,rival=1,argmax=2) for x in (0.,.05,.10)])
  self.assertAlmostEqual(r['secant'],1.);self.assertAlmostEqual(r['curvature'],0.);self.assertFalse(r['nonmonotone'])
 def test_nonmonotone(self):
  r=secant([dict(fresh=True,margin=x,rival=i,argmax=2) for i,x in enumerate((0.,.10,.05))])
  self.assertTrue(r['nonmonotone']);self.assertTrue(r['rival_changed'])
 def test_eventless(self):
  self.assertEqual(secant([dict(fresh=True),dict(fresh=False),dict(fresh=True)])['status'],'eventless_branch')
 def test_decompose(self):
  d=decompose([dict(read_stage=i,W_stage=j,margin=m,rival=1,rank=2) for (i,j),m in zip(((0,0),(0,1),(1,0),(1,1)),(1.,2.,3.,5.))])
  self.assertEqual(d['W_only'],1.);self.assertEqual(d['read_only'],2.);self.assertEqual(d['interaction'],1.);self.assertEqual(d['total'],4.)
 def test_decompose_order(self):
  with self.assertRaises(AssertionError):decompose([dict(read_stage=1,W_stage=0,margin=0)]*4)
if __name__=='__main__':unittest.main()
