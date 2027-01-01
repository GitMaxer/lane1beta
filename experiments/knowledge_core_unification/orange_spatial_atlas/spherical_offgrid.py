"""Refine continuous sparse spherical candidates; no known target count.
Numerical cleanup candidate only, not current observation authority.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation
from .spherical_rotor_generators import generators
from .spherical_atlas import SphericalBand

LIMIT=12
def basis(v):
    ref=np.zeros_like(v)
    ref[np.arange(len(v)),np.argmin(abs(v),axis=1)]=1.
    a=ref-v*np.sum(ref*v,axis=1,keepdims=True)
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=np.cross(v,a)
    # Rotating v about v×a produces derivative a.
    return np.stack((np.cross(v,a),np.cross(v,b)),axis=1)

def jacobian(band,C,axes):
    n=len(C);out=np.zeros((n,2,C.shape[1]));i=0
    for l in range(band.lo,band.hi+1):
        j=i+2*l+1
        g=np.einsum('ni,aij->naj',C[:,i:j],generators(l),optimize=False)
        out[:,:,i:j]=np.einsum('nka,naj->nkj',axes,g,optimize=False);i=j
    return out

def fit_weights(band,v,q):
    C=band.encode(v);w,_=nnls(C.T,q,maxiter=LIMIT*24)
    return C,w,q-w@C

def refine(band,v,q,iterations=3):
    v=np.asarray(v,float).copy()
    C,w,res=fit_weights(band,v,q);start=float(res@res);accepted=0
    for _ in range(iterations):
        axes=basis(v);J=(jacobian(band,C,axes)*w[:,None,None]).reshape(-1,len(q)).T
        delta=np.linalg.solve(J.T@J+1e-4*np.eye(J.shape[1]),J.T@res).reshape(len(v),2)
        norms=np.linalg.norm(delta,axis=1,keepdims=True);delta*=np.minimum(1,.1/np.maximum(norms,1e-12))
        rv=np.einsum('nk,nka->na',delta,axes)
        old=float(res@res);good=False
        for scale in (1.,.5,.25):
            z=Rotation.from_rotvec(rv*scale).apply(v);D,u,r=fit_weights(band,z,q)
            if float(r@r)<old-1e-12:
                v,C,w,res=z,D,u,r;accepted+=1;good=True;break
        if not good:break
    return v,w,res,start,accepted

def offgrid_trace(band,G,grid,q,minthr=.2,exclude=5.,iterations=3):
    v=np.zeros((0,3));res=q.copy();trace=[]
    for _ in range(LIMIT):
        score=G@res
        if len(v):score[np.max(grid@v.T,axis=1)>np.cos(np.radians(exclude))]=-np.inf
        a=int(score.argmax());s=float(score[a])
        if s<minthr:break
        v=np.vstack((v,grid[a]))
        v,w,res,before,accepted=refine(band,v,q,iterations)
        trace.append((s,v.copy(),w.copy(),float(res@res),before,accepted))
    return trace
def read_trace(trace,threshold):
    v=np.zeros((0,3))
    for score,z,w,*_ in trace:
        if score<threshold:break
        v=z
    return v
