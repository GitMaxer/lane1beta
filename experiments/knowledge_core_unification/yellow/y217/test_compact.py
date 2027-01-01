import numpy as np
from prewrite import propose as direct
from compact_prewrite import propose
def test_same_synthetic_candidate():
 x=np.array([1.,1.],np.float32);Q=np.eye(2);S=np.array([[.2,0.],[0.,.2]]);e=np.array([0.,1.],np.float32);y=np.array([0,1]);el=np.array([True,False]);wn=np.ones(2)
 a,ra=direct(S,Q,y,x,e,1.,el,wn);b,rb=propose(S,Q,y,x,e,1.,el,wn)
 assert np.allclose(a,b,atol=1e-6)and abs(ra["teacher_dot"]-rb["teacher_dot"])<1e-6 and np.all(rb["candidate_lower"][0]>=.01-3e-5)
