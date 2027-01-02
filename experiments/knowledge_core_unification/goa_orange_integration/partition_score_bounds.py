"""Detached box uncertainty over a query-dependent partition metric."""
from dataclasses import dataclass,field
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
import numpy as np
from .partition_local_metric import PartitionLocalMetric

def _box(lower,upper,values):
    lo=np.asarray(lower,dtype=np.float64);hi=np.asarray(upper,dtype=np.float64);v=np.asarray(values,dtype=np.float64)
    if (lo.ndim!=1 or hi.shape!=lo.shape or not 1<=len(lo)<=32 or v.ndim!=2 or v.shape[1]!=len(lo)or not 1<=len(v)<=4096 or
        not np.isfinite(np.r_[lo,hi,v.ravel()]).all()or (lo>hi).any()or max(abs(lo).max(),abs(hi).max())>1e6 or abs(v).max()>1e12):
        raise ValueError('bounded finite logit box and coefficient inventory')
    return lo,hi,v

def _pad(lo,hi,v):
    return (2e-10+128*np.finfo(float).eps*(len(lo)+max(abs(lo).max(),abs(hi).max())))*np.maximum(1.,np.max(abs(v),axis=-1))

def ratio_bounds_fast(lower,upper,values):
    lo,hi,v=_box(lower,upper,values);n=len(lo)
    order=np.argsort(v,axis=1,kind='stable')
    L=lo[order];H=hi[order];V=np.take_along_axis(v,order,axis=1)
    choose=np.arange(n)[None,:]<np.arange(n+1)[:,None]
    def sweep(first,second):
        z=np.where(choose[None,:,:],first[:,None,:],second[:,None,:]);z-=z.max(axis=-1,keepdims=True)
        a=np.exp(z);return np.sum(a*V[:,None,:],axis=-1)/a.sum(axis=-1)
    pad=_pad(lo,hi,v)
    lower_bound=np.nextafter(sweep(H,L).min(-1)-pad,-np.inf)
    upper_bound=np.nextafter(sweep(L,H).max(-1)+pad,np.inf)
    return lower_bound,upper_bound

class DecimalRatioReference:
    """Directed 80-digit Decimal enclosure of ideal positive-weight ratios."""
    def __init__(self,lower,upper):
        lo,hi,_=_box(lower,upper,np.zeros((1,len(lower))))
        self.n=len(lo);m=Decimal.from_float(float(hi.max()))
        def weights(values):
            low=[];high=[]
            for x in values:
                q=Decimal.from_float(float(x))
                with localcontext()as c:
                    c.prec=80;c.rounding=ROUND_FLOOR;c.Emin=-999999;c.Emax=999999
                    z=q-m;a=c.exp(z);low.append(max(Decimal(0),c.next_minus(a)))
                with localcontext()as c:
                    c.prec=80;c.rounding=ROUND_CEILING;c.Emin=-999999;c.Emax=999999
                    z=q-m;a=c.exp(z);high.append(c.next_plus(a))
            return tuple(zip(low,high,strict=True))
        self.low=weights(lo);self.high=weights(hi)
    def _vertex(self,v,choose):
        z=tuple(self.high[i]if b else self.low[i]for i,b in enumerate(choose))
        with localcontext()as c:
            c.prec=80;c.rounding=ROUND_FLOOR;c.Emin=-999999;c.Emax=999999
            denlo=sum((a for a,_ in z),Decimal(0))
            numlo=sum((a*q if q>=0 else b*q for q,(a,b)in zip(v,z,strict=True)),Decimal(0))
        with localcontext()as c:
            c.prec=80;c.rounding=ROUND_CEILING;c.Emin=-999999;c.Emax=999999
            denhi=sum((b for _,b in z),Decimal(0))
            numhi=sum((b*q if q>=0 else a*q for q,(a,b)in zip(v,z,strict=True)),Decimal(0))
        if denlo<=0:return min(v),max(v)
        with localcontext()as c:
            c.prec=80;c.rounding=ROUND_FLOOR;c.Emin=-999999;c.Emax=999999
            l=numlo/(denhi if numlo>=0 else denlo)
        with localcontext()as c:
            c.prec=80;c.rounding=ROUND_CEILING;c.Emin=-999999;c.Emax=999999
            h=numhi/(denlo if numhi>=0 else denhi)
        return l,h
    def bounds(self,values):
        v=np.asarray(values,dtype=np.float64)
        if v.ndim!=1 or len(v)!=self.n or not np.isfinite(v).all()or abs(v).max()>1e12:raise ValueError('bounded ideal ratio coefficients')
        a=tuple(Decimal.from_float(float(x))for x in v);order=sorted(range(self.n),key=lambda i:(a[i],i))
        low=[];high=[]
        for k in range(self.n+1):
            s=set(order[:k]);flags=tuple(i in s for i in range(self.n))
            low.append(self._vertex(a,flags)[0]);high.append(self._vertex(a,tuple(not b for b in flags))[1])
        return float(np.nextafter(float(min(low)),-np.inf)),float(np.nextafter(float(max(high)),np.inf))

def gatebox_bounds(lower,upper,values):
    lo,hi,v=_box(lower,upper,values);n=len(lo)
    # Exact ideal coordinate extrema (with conservative numeric pad).
    gl,gh=ratio_bounds_fast(lo,hi,np.eye(n));gl=np.maximum(0.,gl);gh=np.minimum(1.,gh)
    base=1.-gl.sum();capacity=gh-gl
    if base<0 or capacity.sum()<base:return v.min(axis=1)-_pad(lo,hi,v),v.max(axis=1)+_pad(lo,hi,v)
    order=np.argsort(v,axis=1,kind='stable')
    def allocate(o):
        cap=capacity[o];before=np.cumsum(cap,axis=-1)-cap
        mass=np.clip(base-before,0.,cap)
        return v@gl+np.sum(np.take_along_axis(v,o,axis=1)*mass,axis=-1)
    pad=_pad(lo,hi,v)
    return np.nextafter(allocate(order)-pad,-np.inf),np.nextafter(allocate(order[:,::-1])+pad,np.inf)

@dataclass(frozen=True)
class PartitionScoreBounds:
    gatebox_lower:tuple
    gatebox_upper:tuple
    ratio_lower:tuple
    ratio_upper:tuple
    pair_lower:tuple
    pair_upper:tuple
    gatebox_winner:int|None
    ratio_winner:int|None
    pair_winner:int|None
    pair_possible:tuple
    reference_checks:int
    execution_permitted:bool=field(default=False,init=False)

def _winner(l,h):
    n=len(l);return next((i for i in range(n)if all(i==j or h[i]<l[j]for j in range(n))),None)

def bound_partition_scores(model,query_lower,query_upper,targets,*,verify_pair=True):
    if type(model)is not PartitionLocalMetric or type(verify_pair)is not bool:raise ValueError('explicit detached partition model')
    D=model.dimension;lo=np.asarray(query_lower,dtype=np.float64);hi=np.asarray(query_upper,dtype=np.float64);y=np.asarray(targets,dtype=np.float64)
    if lo.shape!=(D,)or hi.shape!=lo.shape or y.ndim!=2 or y.shape[1]!=D or not 1<=len(y)<=64 or not np.isfinite(np.r_[lo,hi,y.ravel()]).all()or (lo>hi).any()or max(abs(lo).max(),abs(hi).max())>1e6 or abs(y).max()>1e3:
        raise ValueError('bounded finite query and target inventory')
    q=np.asarray(model.coefficients);w=q[:D];P=q[D:].reshape(D,D);n=len(y)
    if (P<0).any()or not np.isfinite(q).all()or abs(q).max()>8.00000001:raise ValueError('bounded positive target metric')
    lower=np.r_[lo[:-1],0.];upper=np.r_[hi[:-1],0.];V=(y*y)@P.T;C=-2*y*w[None]
    score_pad=(2e-10+128*np.finfo(float).eps*(D+max(abs(lo).max(),abs(hi).max())))*max(1.,float(abs(V).max()),float(abs(C).max())*max(abs(lo).max(),abs(hi).max())*D)
    def combine(a,b,c):
        l=np.minimum(c*lo,c*hi).sum(-1);h=np.maximum(c*lo,c*hi).sum(-1)
        return np.nextafter((a+l-2*score_pad)/D,-np.inf),np.nextafter((b+h+2*score_pad)/D,np.inf)
    gl,gh=combine(*gatebox_bounds(lower,upper,V),C)
    rl,rh=combine(*ratio_bounds_fast(lower,upper,V),C)
    vp=(V[:,None,:]-V[None,:,:]).reshape(n*n,D);cp=(C[:,None,:]-C[None,:,:]).reshape(n*n,D)
    pl,ph=combine(*ratio_bounds_fast(lower,upper,vp),cp);pl=pl.reshape(n,n);ph=ph.reshape(n,n)
    np.fill_diagonal(pl,0.);np.fill_diagonal(ph,0.)
    win=next((i for i in range(n)if all(i==j or ph[i,j]<0. for j in range(n))),None)
    checks=0
    if win is not None and verify_pair:
        ref=DecimalRatioReference(lower,upper)
        for j in range(n):
            if j==win:continue
            checks+=1;a,b=ref.bounds(vp[win*n+j]);_,h=combine(a,b,cp[win*n+j])
            if not float(h)<0.:win=None;break
    possible=tuple(i for i in range(n)if not any(i!=j and pl[i,j]>0. for j in range(n)))
    return PartitionScoreBounds(tuple(map(float,gl)),tuple(map(float,gh)),tuple(map(float,rl)),tuple(map(float,rh)),
        tuple(tuple(map(float,z))for z in pl),tuple(tuple(map(float,z))for z in ph),_winner(gl,gh),_winner(rl,rh),win,possible,checks)
