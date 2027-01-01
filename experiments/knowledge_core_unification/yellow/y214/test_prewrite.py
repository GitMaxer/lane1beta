import numpy as np
import pytest
from prewrite import propose
def test_selective_and_numerical():
 x=np.array([1.,1.],np.float32);Q=np.array([[1.,0.],[0.,1.]]);S=np.array([[.2,0.],[0.,.2]]);e=np.array([0.,1.],np.float32);y=np.array([0,1]);el=np.array([True,False]);wn=np.ones(2)
 z,r=propose(S,Q,y,x,e,1.,el,wn);assert r["teacher_dot"]>=r["scalar_dot"] and r["candidate_lower"][0]>=.01-3e-5 and r["candidate_lower"][0]>0
def test_numerical_refusal_overly_loose():
 x=np.array([1.,1.],np.float32);Q=np.array([[1.,0.]]);S=np.array([[.2,0.]]);e=np.array([0.,1.],np.float32);y=np.array([0]);el=np.array([True]);wn=np.array([1e7,1e7])
 with pytest.raises(ValueError,match="lacks pre-write"):propose(S,Q,y,x,e,1.,el,wn)
