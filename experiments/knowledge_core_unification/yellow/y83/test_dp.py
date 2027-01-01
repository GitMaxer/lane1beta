import unittest,numpy as np,itertools
from dose_dp import allocate,forecast
class T(unittest.TestCase):
 def test_dose_and_optimal(self):
  r={str(i):[-.5+.04*i,-.2+.04*i,.1+.04*i]for i in range(9)};d=allocate(r);self.assertEqual(sum(d["counts"].values()),9);self.assertLessEqual(max(d["counts"].values()),2)
  def score(n):
   a=b=c=0
   for k,v in zip(sorted(r),n):
    m=r[k];a+=int(m[0]<.05 and m[v]>=.05);b+=max(0,.05-m[0])-max(0,.05-m[v]);c-=v if m[0]>=.05 else 0
   return a,b,c
  opt=max(score(n)for n in itertools.product(range(3),repeat=9)if sum(n)==9);self.assertAlmostEqual(d["objective"][0],opt[0]);self.assertAlmostEqual(d["objective"][1],opt[1])
 def test_understood_source(self):
  r={str(i):[1,1.2,1.3]if i<2 else [-.4,-.01,.3]for i in range(9)}
  d=allocate(r);self.assertEqual(d["counts"]["0"]+d["counts"]["1"],0)
 def test_own_monotone(self):self.assertTrue(np.all(np.diff(forecast([0.,1.,-.1],0,1.2,.3))>0))
 def test_invalid(self):
  with self.assertRaises(ValueError):allocate({})
if __name__=="__main__":unittest.main()
