import numpy as np
from direction import choose,intervals
def test_selective_retains_orthogonal_plasticity():
 x=np.array([1.,1.],np.float32);q=np.array([[1.,0.]]);S=np.array([[.2,0.]]);y=np.array([0]);e=np.array([0.,1.]);b=np.array([.19,.19],np.float32)
 z,m,r=choose(x,q,S,y,e,1.,b,np.array([True]))
 assert m[0]>=.01-3e-7 and r["teacher_dot"]>r["scalar_dot"] and np.linalg.norm(z)<=np.linalg.norm(x)+1e-7
def test_nonorigin_pareto():
 x=np.array([1.,1.],np.float32);q=np.eye(2);S=np.array([[.2,0.],[0.,.2]]);y=np.array([0,1]);e=np.array([0.,1.]);b=np.array([.19,.19],np.float32)
 z,m,r=choose(x,q,S,y,e,1.,b,np.array([True,False]),pareto=True)
 assert m[0]>=.01-3e-7 and m[1]>=.39-5e-7 and r["teacher_dot"]>=r["scalar_dot"] and r["all_scalar_regressions"]==0
