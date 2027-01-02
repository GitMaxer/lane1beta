import unittest,numpy as np
from amplitude_chart import feature,raw_feature,amplitude_pack,ChartMap
from receptor import Receiver,receiver_pack,role_feature
from geometry import ROLE
class TestAmplitude(unittest.TestCase):
 def test_stock(self):
  r=np.random.default_rng(42);b=r.normal(size=7);c=r.normal(size=(7,64))
  np.testing.assert_array_equal(feature(raw_feature(b,c)),role_feature(b,c))
 def test_ratio(self):
  x=np.ones(67);y=x.copy();y[:3]*=2
  np.testing.assert_array_equal(feature(x),feature(y));self.assertGreater(np.linalg.norm(feature(x,'joint')-feature(y,'joint')),0)
  self.assertAlmostEqual(np.linalg.norm(feature(y,'ratio_sham')),1.)
 def test_stock_pack(self):
  r=np.random.default_rng(100);n=64;g=r.uniform(.5,2,n);a=r.normal(size=(n,7));b=r.normal(size=7);ff=r.normal(size=(n,64));c=r.normal(size=(7,64));w=r.uniform(0,1,n)
  m={'base':Receiver.zero(n),'test':Receiver(r.normal(size=(n,1))*.01,r.normal(size=(67,1))*.01)}
  x,p,_,_=receiver_pack(g,a,b,ff,c,w,m);y,q,_,_=amplitude_pack(g,a,b,ff,c,w,{k:ChartMap(v) for k,v in m.items()});self.assertEqual(p,q)
  for k in x:np.testing.assert_array_equal(x[k],y[k])
if __name__=='__main__':unittest.main()
