"""Exact observation-space kernel ridge and old RKHS span residual."""
import numpy as np
LAM=.05
def kernel(x,z,kind):
    x=np.asarray(x,float);z=np.asarray(z,float);d=x@z.T
    if kind=='linear':return d
    if kind=='angular':return np.exp(4*(d-1))
    raise ValueError('kernel')
def solve(A,y,kind):
    K=kernel(A,A,kind);return np.linalg.solve((K+K.T)*.5+LAM*np.eye(len(A)),y)
def projector(A,kind):
    K=kernel(A,A,kind);s,U=np.linalg.eigh((K+K.T)*.5);keep=s>1e-10
    return (U[:,keep]/s[keep])@U[:,keep].T,int(keep.sum())
def residual_kernel(x,z,A,P,kind):
    return kernel(x,z,kind)-kernel(x,A,kind)@P@kernel(A,z,kind)
def protected(A,Y,B,Z,kind):
    alpha=solve(A,Y,kind);P,rank=projector(A,kind)
    E=Z-kernel(B,A,kind)@alpha
    R=residual_kernel(B,B,A,P,kind);beta=np.linalg.solve((R+R.T)*.5+LAM*np.eye(len(B)),E)
    def f(x):return kernel(x,A,kind)@alpha+residual_kernel(x,B,A,P,kind)@beta
    drift=float(np.max(abs(f(A)-kernel(A,A,kind)@alpha)))
    if drift>1e-9:raise ValueError('old feature prediction changed')
    return f,drift,rank,A.size+B.size+alpha.size+beta.size+P.size
