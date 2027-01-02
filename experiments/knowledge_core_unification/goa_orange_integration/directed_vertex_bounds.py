"""Small-D exact ideal shared-query support certificate, finite padded."""
from dataclasses import dataclass,field
import numpy as np
from .directed_joint_bounds import bound_directed_joint

@dataclass(frozen=True)
class VertexCertificate:
    pair_lower:tuple
    pair_upper:tuple
    possible:tuple
    winner:int|None
    vertices:int
    checked_vertices:int
    peak_working_array_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _vertices(l,h,indices,dtype):
    dims=np.flatnonzero(l!=h);q=np.broadcast_to(l,(len(indices),len(l))).astype(dtype,copy=True)
    if len(dims):q[:,dims]=np.where((indices[:,None]>>np.arange(len(dims)))&1,h[dims],l[dims])
    return q

def _support(q,a,b,W,p):
    z=q@W
    z=z[:,None,:];a=a[None,:,:];b=b[None,:,:]
    # The upper support always lies at a target endpoint.
    al=p*a*a-2*z*a;bl=p*b*b-2*z*b
    maxs=np.maximum(al,bl).sum(axis=-1)
    # Minimum quadratic, including zero target penalty.
    o=np.zeros_like(z);np.divide(z,p,out=o,where=p>0)
    # For p=0, endpoint depends on sign; no division by zero.
    o=np.where(p>0,np.clip(o,a,b),np.where(z>0,b,a))
    mins=(p*o*o-2*z*o).sum(axis=-1)
    return mins,maxs,al.nbytes+bl.nbytes+o.nbytes+z.nbytes

def certify_vertices(model,lo,hi,yl,yh,*,cap_vertices=4096,chunk=128):
    base=bound_directed_joint(model,lo,hi,yl,yh)
    d=model.dimension;c=np.asarray(model.coefficients)
    if d>12 or type(cap_vertices)is not int or not 1<=cap_vertices<=4096 or type(chunk)is not int or not 1<=chunk<=256:raise ValueError('bounded local vertex inventory')
    l,h,a,b=map(lambda z:np.asarray(z,dtype=float),(lo,hi,yl,yh));n=len(a);W,p=c[:d*d].reshape(d,d),c[d*d:];v=1<<int(np.count_nonzero(l!=h))
    if v>cap_vertices:return VertexCertificate(base.pair_lower,base.pair_upper,base.pair_possible,base.pair_winner,0,0,0)
    scale=max(1.,abs(c).max()*max(1.,abs(l).max(),abs(h).max(),abs(a).max(),abs(b).max())**2*d*d)
    pad=(2e-10+128*np.finfo(float).eps*d)*scale/d
    U=np.full((n,n),-np.inf);peak=0
    for start in range(0,v,chunk):
        q=_vertices(l,h,np.arange(start,min(start+chunk,v)),float)
        mn,mx,sz=_support(q,a,b,W,p)
        gaps=mx[:,:,None]-mn[:,None,:]
        U=np.maximum(U,gaps.max(axis=0)/d);peak=max(peak,sz+q.nbytes+mn.nbytes+mx.nbytes+gaps.nbytes)
    U=np.minimum(np.nextafter(U+pad,np.inf),base.pair_upper);np.fill_diagonal(U,0.)
    L=-U.T
    win=next((i for i in range(n)if all(i==j or U[i,j]<0 for j in range(n))),None);checked=0
    if win is not None and win!=base.pair_winner:
        # Independently recompute every vertex using longdouble, only one proposed pivot vs all rivals.
        dtype=np.longdouble;aw,bw,Ww,pw=[x.astype(dtype)for x in (a,b,W,p)]
        ok=True
        for start in range(0,v,chunk):
            q=_vertices(l,h,np.arange(start,min(start+chunk,v)),dtype)
            z=q@Ww;mx=np.maximum(pw*aw[win]**2-2*z*aw[win],pw*bw[win]**2-2*z*bw[win]).sum(axis=1)
            for j in range(n):
                if j==win:continue
                nz=pw>0;point=np.where(z>0,bw[j],aw[j]);point[:,nz]=np.minimum(bw[j,nz],np.maximum(aw[j,nz],z[:,nz]/pw[nz]))
                other=(pw*point**2-2*z*point).sum(axis=1)
                if np.any((mx-other)/d+pad>=0):ok=False;break
            checked+=len(q)
            if not ok:break
        if not ok:
            # No extra possible-set elimination on a disputed proof.
            return VertexCertificate(base.pair_lower,base.pair_upper,base.pair_possible,base.pair_winner,v,checked,peak)
    possible=tuple(i for i in range(n)if not any(i!=j and L[i,j]>0 for j in range(n)))
    return VertexCertificate(tuple(tuple(map(float,r))for r in L),tuple(tuple(map(float,r))for r in U),possible,win,v,checked,peak)
