"""Conservative detached joint interval scores for full directed geometry."""
from fractions import Fraction as F
import numpy as np
from .contrastive_orientation import ContrastiveOrientation
from .partition_joint_bounds import PartitionJointBounds,_square_range,_winner

def _lin(l,h,W):
    pos=np.maximum(W,0);neg=np.minimum(W,0)
    return l@pos+h@neg,h@pos+l@neg
def _prod(l,h,a,b):
    v=np.stack(np.broadcast_arrays(l*a,l*b,h*a,h*b))
    return v.min(axis=0).sum(axis=-1),v.max(axis=0).sum(axis=-1)
def _bi(l,h,a,b,W):
    zl,zh=_lin(l,h,W);tl,th=_lin(a,b,W.T)
    L,H=_prod(zl,zh,a,b);M,N=_prod(l,h,tl,th)
    return -2*np.minimum(H,N),-2*np.maximum(L,M)
def _exact_pair(l,h,yl,yh,W,p,i,j):
    q=lambda x:F(float(x))
    L=list(map(q,l));H=list(map(q,h));A=[q(a)-q(b) for a,b in zip(yl[i],yh[j])];B=[q(a)-q(b) for a,b in zip(yh[i],yl[j])]
    W=[[q(x)for x in r]for r in W]
    def lin(l,h,W):
        return [(sum(min(l[k]*v,h[k]*v)for k,v in enumerate(r)),sum(max(l[k]*v,h[k]*v)for k,v in enumerate(r)))for r in zip(*W)]
    def lower(l,h,z):
        return sum(min(a*c,a*d,b*c,b*d)for a,b,(c,d)in zip(l,h,z))
    lo=max(lower(A,B,lin(L,H,W)),lower(L,H,lin(A,B,list(zip(*W)))))
    def sq(a,b):
        a,b=q(a),q(b);return (F(0) if a<=0<=b else min(a*a,b*b)),max(a*a,b*b)
    upper=sum(q(w)*(sq(a,b)[1]-sq(c,d)[0])for w,a,b,c,d in zip(p,yl[i],yh[i],yl[j],yh[j]))-2*lo
    return upper/len(L)

def bound_directed_joint(model,lower,upper,target_lower,target_upper):
    if type(model)is not ContrastiveOrientation or model.mode!='cross_full' or not 1<=model.dimension<=32:raise ValueError('full directed model required')
    d=model.dimension;c=np.asarray(model.coefficients,dtype=float)
    l,h,yl,yh=map(lambda z:np.asarray(z,dtype=float),(lower,upper,target_lower,target_upper))
    if c.shape!=(d*d+d,)or l.shape!=(d,)or h.shape!=l.shape or yl.ndim!=2 or yl.shape!=yh.shape or yl.shape[1]!=d or not 1<=len(yl)<=64:raise ValueError('bounded compatible shape')
    if not np.isfinite(np.r_[c,l,h,yl.ravel(),yh.ravel()]).all()or (l>h).any()or (yl>yh).any()or max(abs(c).max(),abs(l).max(),abs(h).max(),abs(yl).max(),abs(yh).max())>1e6:raise ValueError('finite bounded interval')
    W,p=c[:d*d].reshape(d,d),c[d*d:]
    if (p<0).any():raise ValueError('nonnegative target penalty')
    n=len(yl);a,b=_square_range(yl,yh);a,b=a@p,b@p
    scale=max(1.,abs(c).max()*max(1.,abs(l).max(),abs(h).max(),abs(yl).max(),abs(yh).max())**2*d*d)
    pad=(2e-10+128*np.finfo(float).eps*d)*scale
    def box(a,b,L,H):return np.nextafter((a+L-pad)/d,-np.inf),np.nextafter((b+H+pad)/d,np.inf)
    lower,upper=box(a,b,*_bi(l,h,yl,yh,W))
    aa=(a[:,None]-b[None,:]).ravel();bb=(b[:,None]-a[None,:]).ravel()
    dl=(yl[:,None,:]-yh[None,:,:]).reshape(n*n,d);dh=(yh[:,None,:]-yl[None,:,:]).reshape(n*n,d)
    pl,ph=box(aa,bb,*_bi(l,h,dl,dh,W));pl=pl.reshape(n,n);ph=ph.reshape(n,n)
    np.fill_diagonal(pl,0);np.fill_diagonal(ph,0)
    win=next((i for i in range(n)if all(i==j or ph[i,j]<0 for j in range(n))),None);checks=0
    if win is not None:
        for j in range(n):
            if j==win:continue
            checks+=1
            if _exact_pair(l,h,yl,yh,W,p,win,j)+F(float(pad/d))>=0:win=None;break
    possible=tuple(i for i in range(n)if not any(i!=j and pl[i,j]>0 for j in range(n)))
    arr=lambda x:tuple(map(float,x));mat=lambda x:tuple(arr(r)for r in x)
    return PartitionJointBounds(arr(lower),arr(upper),arr(lower),arr(upper),mat(pl),mat(ph),_winner(lower,upper),_winner(lower,upper),win,possible,checks)
