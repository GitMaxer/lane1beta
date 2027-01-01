import itertools
import numpy as np
from robust_frontier import box_margin_lower,margin

def test_independent_box_endpoint_exact():
 rng=np.random.default_rng(413)
 scores=rng.normal(size=(5,11));target=np.array([0,5,7,10,3])
 d=[rng.normal(size=scores.shape) for _ in range(5)]
 for lo,hi in [(0.,1.),(.2,.8),(0.,2.),(1.,1.)]:
  actual=box_margin_lower(scores,d,target,lo,hi)
  corners=[margin(scores+sum(x*z for x,z in zip(a,d)),target) for a in itertools.product((lo,hi),repeat=len(d))]
  np.testing.assert_allclose(actual,np.min(corners,axis=0),atol=1e-12,rtol=0)
  for _ in range(20):
   alpha=rng.uniform(lo,hi,len(d))
   assert np.all(margin(scores+sum(x*z for x,z in zip(alpha,d)),target)>=actual-1e-12)

def test_joint_nominal_cancellation_can_hide_unsafe_single_event():
 scores=np.array([[.2,0.,-.1]])
 target=np.array([0])
 d=[np.array([[-.3,0.,0.]]),np.array([[.5,0.,0.]])]
 assert margin(scores+sum(d),target)[0]>.2
 np.testing.assert_allclose(box_margin_lower(scores,d,target),[-.1])
