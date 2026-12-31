import unittest,numpy as np
from .geometry import plan,identify
class Test(unittest.TestCase):
 def test_fit_does_not_use_held(self):
    a=np.ones((8,2));b=a.copy();b[:2,1]=-1
    p={'a':a,'b':b};w,c=plan(p)
    self.assertGreater(c['maximin_margin'],c['uniform_margin']);np.testing.assert_allclose(w[:2],[.5,.5]);self.assertEqual(identify(b,p,w),'b')
    self.assertIsNone(identify(np.zeros((8,2)),p,w))
 def test_missing_and_tie(self):
    a=np.zeros((8,2));a[0]=[1,0];b=a.copy();b[0]=[0,1]
    w,c=plan({'a':a,'b':b});self.assertEqual(c['reason'],'fewer than two shared fit phases');self.assertEqual(identify(a,{'a':a,'b':b},w),'a')
    self.assertIsNone(identify(a,{'a':a,'b':a},w))
if __name__=='__main__':unittest.main()
