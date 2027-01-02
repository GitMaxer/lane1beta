import unittest,numpy as np
from test_pair_local import rec
from trajectory_credit import terminal_contrast,trajectory_gradient,acquire_trajectory
from consolidation import Memory
class Trajectory(unittest.TestCase):
 def test_no_future_or_fake_terminal_event(self):
  a=rec([-.01,.02],[1,1]);b=rec([-.02,.02],[0,1]);np.testing.assert_equal(terminal_contrast(a,b),[0,0]);p=[dict(phase=1,paths=([{0:a}],[{0:b}]))]*2;d,r=acquire_trajectory(p,[Memory.empty(2)]);self.assertEqual(d[0].norm,0.)
 def test_missing_tick_consumes_age(self):
  a=rec([-.01,.01],[0,1]);t=np.array([1.,-1.]);g,_,_=trajectory_gradient([a,None,None],t,.5,'ordered');one,_,_=trajectory_gradient([a],t,.5,'ordered');np.testing.assert_allclose(g,.25*one);last,_,_=trajectory_gradient([a,None,None],t,.5,'last');self.assertEqual(np.linalg.norm(last),0.)
 def test_trace_order_not_sum(self):
  a=rec([-.01,.01],[0,1]);b=rec([-.01,.01],[0,1]);b['feature']=np.roll(b['feature'],1);t=np.array([1.,-1.]);g,_,_=trajectory_gradient([a,b],t,.5,'ordered');h,_,_=trajectory_gradient([a,b],t,.5,'reverse');self.assertGreater(np.linalg.norm(g-h),0);x,_,_=trajectory_gradient([a,b],t,.5,'uniform');y,_,_=trajectory_gradient([b,a],t,.5,'uniform');np.testing.assert_allclose(x,y)
if __name__=='__main__':unittest.main()
