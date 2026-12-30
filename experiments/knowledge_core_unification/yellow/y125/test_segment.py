import numpy as np
from slab import margins,intervals
from align import choose
from joint_relaxed import choose as stop_choose

def test_observed_endpoint_floor_implies_intermediate_floor():
 rng=np.random.default_rng(59)
 P=rng.normal(size=(6,13));C=P+.3*rng.normal(size=P.shape)
 W=rng.normal(size=(13,9));y=np.argmax(P@W,axis=1)
 Q=np.vstack([P,C]);yy=np.tile(y,2);S=Q@W
 x=rng.normal(size=13);e=rng.normal(size=9);g=.1
 l,h,m,f=intervals(S,yy,e,g)
 z,_,_=choose(x,C[0],Q,l,h)
 A=W+g*np.outer(z,e);a=margins(Q@A,yy)
 mask=(m[:6]>0)&(m[6:]>0)
 assert mask.any()
 assert np.all(a[m>0]>=f[m>0]-1e-8)
 for t in np.linspace(0,1,21):
  v=margins(((1-t)*P+t*C)@A,y)
  assert np.all(v[mask]>=(np.minimum(f[:6],f[6:]))[mask]-1e-8)

def test_joint_stop_retains_teacher_constraint_and_two_anchors():
 rng=np.random.default_rng(61)
 P=rng.normal(size=(6,13));C=P+.1*rng.normal(size=P.shape)
 W=rng.normal(size=(13,9));y=np.argmax(P@W,axis=1);Q=np.vstack([P,C]);yy=np.tile(y,2);S=Q@W
 x=rng.normal(size=13);z=.8*x;e=rng.normal(size=9);g=.1
 A=rng.normal(size=(4,13));b=np.zeros(4)-.1
 q,_,_=stop_choose(x,z,Q,S,yy,e,g,A,b,.01)
 a=margins(S+g*np.outer(Q@q,e),yy);m=margins(S,yy);f=np.clip(m,0.,.01)
 assert np.all(a[m>0]>=f[m>0]-1e-8) and np.all(A@q>=b-1e-8)
 assert np.linalg.norm(q)<=np.linalg.norm(z)+1e-8
