import numpy as np
from dual import solve
def test_bound_simple():
 x=np.array([1.,1.]);Q=np.array([[1.,0.]]);lo=np.array([-np.inf]);hi=np.array([.2]);inc=np.array([.2,.2])
 z,r=solve(x,Q,lo,hi,inc);v=.2+np.sqrt(2-.04)
 assert r["primal_valid"] and abs(x@z-v)<1e-7 and r["dual_upper"]>=v-1e-8 and r["dual_upper"]-v<1e-7
def test_nonorigin():
 x=np.array([1.,1.]);Q=np.eye(2);lo=np.array([.1,.4]);hi=np.array([.2,np.inf]);inc=np.array([.15,.4])
 z,r=solve(x,Q,lo,hi,inc);assert r["primal_valid"]and z[0]<=.2+1e-8 and z[1]>=.4-1e-8 and r["primal_dot"]<=r["dual_upper"]+1e-8
