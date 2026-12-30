import numpy as np
from cone import rotate
def test_own_improvement_and_protected():
 H=np.array([[1.,0.,0.]]);z=x=np.array([0.,1.,0.]);S=np.array([[0.,0.,1.]])
 r,m=rotate(H,S,z,x,0)
 assert m["status"]=="improved" and r[2]>0 and r[1]>=.75*.99-1e-10 and abs(r[0])<1e-12
def test_conflicting_stop_blocks():
 H=np.array([[1.,0.,0.]]);z=x=np.array([0.,1.,0.]);S=np.array([[0.,0.,1.],[0.,0.,-1.]])
 r,m=rotate(H,S,z,x,0)
 assert m["angle"]==0 and np.array_equal(r,.75*z)
def test_same_norm_and_teacher():
 H=np.array([[1.,0.,0.,0.]]);z=np.array([0.,1.,0.,0.]);x=np.array([0.,1.,-.1,0.]);S=np.array([[0.,0.,1.,0.]])
 r,m=rotate(H,S,z,x,0)
 assert np.isclose(np.linalg.norm(r),.75) and x@r>=.99*.75-1e-10
