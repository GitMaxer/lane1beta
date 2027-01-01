import numpy as np
from shortcut_prewrite import propose

def test_full_radius_identity():
 x=np.array([1.,1.],np.float32); Q=np.array([[1.,0.]]); S=np.array([[2.,0.]]); e=np.array([0.,1.],np.float32); y=np.array([0]); el=np.array([True]); wn=np.ones(2)
 z,r=propose(S,Q,y,x,e,.1,el,wn);assert r["full_native_radius_shortcut"] and np.array_equal(z,x) and r["teacher_dot"]==r["dual_upper"]

def test_constrained_fallback():
 x=np.array([1.,1.],np.float32); Q=np.array([[1.,0.]]); S=np.array([[.2,0.]]); e=np.array([0.,1.],np.float32); y=np.array([0]); el=np.array([True]); wn=np.ones(2)
 z,r=propose(S,Q,y,x,e,1.,el,wn);assert not r["full_native_radius_shortcut"] and r["scalar_alpha"]<1 and r["candidate_lower"][0]>0
