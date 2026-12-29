import unittest,numpy as np
from contextual_geometry import *
class Tests(unittest.TestCase):
 def test_gradient(self):
  x=np.array([[0,1,0],[2,3,1],[0,2,1]]);y=np.array([.3,-1.,2.])
  for mode in ("additive","shared","separate","contextual"):
   m=Geometry(4,2,2,mode);loss,g=m.lossgrad(x,y,.01)
   for k,v in m.p.items():
    ix=(0,)*v.ndim;old=v[ix];v[ix]=old+1e-6;p=m.lossgrad(x,y,.01)[0];v[ix]=old-1e-6;q=m.lossgrad(x,y,.01)[0];v[ix]=old
    self.assertAlmostEqual((p-q)/2e-6,g[k][ix],places=7)
 def test_open(self):
  m=Geometry();y,mask=m.safe_predict(np.array([[0,0,0],[32,0,0],[0,0,4],[-1,0,0]]))
  self.assertEqual(mask.tolist(),[True,False,False,False]);self.assertTrue(np.isnan(y[1:]).all())
 def test_intervals(self):
  self.assertEqual(interval_class(np.array([2.,.1,-2.]),.2,[0]).tolist(),[1,-1,0])
  self.assertEqual(quantile(np.arange(19),.1),17)
