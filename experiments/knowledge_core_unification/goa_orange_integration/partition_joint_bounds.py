"""Detached partial query AND candidate target boxes for partition local metric."""
from dataclasses import dataclass,field
import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_score_bounds import ratio_bounds_fast,gatebox_bounds,DecimalRatioReference,_winner

@dataclass(frozen=True)
class PartitionJointBounds:
    independent_lower:tuple
    independent_upper:tuple
    ratio_lower:tuple
    ratio_upper:tuple
    pair_lower:tuple
    pair_upper:tuple
    independent_winner:int|None
    ratio_winner:int|None
    pair_winner:int|None
    pair_possible:tuple
    reference_checks:int
    execution_permitted:bool=field(default=False,init=False)

def _square_range(a,b):
    x=a*a;y=b*b
    return np.where((a<=0)&(b>=0),0.,np.minimum(x,y)),np.maximum(x,y)

def _bilinear_range(lo,hi,yl,yh,w):
    products=np.stack((yl*lo,yl*hi,yh*lo,yh*hi),axis=0)*(-2*w)
    return products.min(0).sum(-1),products.max(0).sum(-1)

def bound_partition_joint(model,query_lower,query_upper,target_lower,target_upper,*,verify_pair=True):
    if type(model)is not PartitionLocalMetric or type(verify_pair)is not bool:raise ValueError('explicit detached partition model')
    D=model.dimension;lo=np.asarray(query_lower,dtype=float);hi=np.asarray(query_upper,dtype=float);yl=np.asarray(target_lower,dtype=float);yh=np.asarray(target_upper,dtype=float)
    if lo.shape!=(D,)or hi.shape!=lo.shape or yl.ndim!=2 or yl.shape!=yh.shape or yl.shape[1]!=D or not 1<=len(yl)<=64 or not np.isfinite(np.r_[lo,hi,yl.ravel(),yh.ravel()]).all()or (lo>hi).any()or(yl>yh).any()or max(abs(lo).max(),abs(hi).max())>1e6 or max(abs(yl).max(),abs(yh).max())>1e3:
        raise ValueError('bounded finite query and candidate target boxes')
    q=np.asarray(model.coefficients);w=q[:D];P=q[D:].reshape(D,D);n=len(yl)
    if (P<0).any()or not np.isfinite(q).all()or abs(q).max()>8.00000001:raise ValueError('bounded positive target metric')
    lower=np.r_[lo[:-1],0.];upper=np.r_[hi[:-1],0.];y2l,y2h=_square_range(yl,yh)
    vl=y2l@P.T;vh=y2h@P.T;scale=max(1.,float(abs(vl).max()),float(abs(vh).max()),2*abs(w).max()*max(abs(lo).max(),abs(hi).max())*max(abs(yl).max(),abs(yh).max())*D)
    pad=(2e-10+128*np.finfo(float).eps*(D+max(abs(lo).max(),abs(hi).max())))*scale
    def combine(a,b,l,h):return np.nextafter((a+l-2*pad)/D,-np.inf),np.nextafter((b+h+2*pad)/D,np.inf)
    ll,lh=_bilinear_range(lo,hi,yl,yh,w)
    pl,ph=ratio_bounds_fast(lower,upper,P.T);pl=np.maximum(0.,pl)
    il=np.sum(y2l*pl,axis=1);ih=np.sum(y2h*ph,axis=1)
    gl,_=gatebox_bounds(lower,upper,vl);_,gh=gatebox_bounds(lower,upper,vh)
    il,ih=combine(np.maximum(il,gl),np.minimum(ih,gh),ll,lh)
    rl,_=ratio_bounds_fast(lower,upper,vl);_,rh=ratio_bounds_fast(lower,upper,vh)
    rl,rh=combine(rl,rh,ll,lh)
    vpairl=(vl[:,None,:]-vh[None,:,:]).reshape(n*n,D);vpairh=(vh[:,None,:]-vl[None,:,:]).reshape(n*n,D)
    ydl=(yl[:,None,:]-yh[None,:,:]).reshape(n*n,D);ydh=(yh[:,None,:]-yl[None,:,:]).reshape(n*n,D)
    pll,plh=_bilinear_range(lo,hi,ydl,ydh,w)
    a,_=ratio_bounds_fast(lower,upper,vpairl);_,b=ratio_bounds_fast(lower,upper,vpairh)
    pairl,pairh=combine(a,b,pll,plh);pairl=pairl.reshape(n,n);pairh=pairh.reshape(n,n)
    np.fill_diagonal(pairl,0.);np.fill_diagonal(pairh,0.)
    win=next((i for i in range(n)if all(i==j or pairh[i,j]<0. for j in range(n))),None);checks=0
    if win is not None and verify_pair:
        ref=DecimalRatioReference(lower,upper)
        for j in range(n):
            if j==win:continue
            checks+=1;idx=win*n+j;_,h=ref.bounds(vpairh[idx]);_,v=combine(0.,h,0.,plh[idx])
            if not float(v)<0.:win=None;break
    possible=tuple(i for i in range(n)if not any(i!=j and pairl[i,j]>0. for j in range(n)))
    return PartitionJointBounds(tuple(map(float,il)),tuple(map(float,ih)),tuple(map(float,rl)),tuple(map(float,rh)),
        tuple(tuple(map(float,z))for z in pairl),tuple(tuple(map(float,z))for z in pairh),_winner(il,ih),_winner(rl,rh),win,possible,checks)
