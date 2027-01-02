"""Vectorized conservative supporting lower bounds of local convex score cells."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import TriangleEnvelope

@dataclass(frozen=True)
class FastDirectedBounds:
    lower:tuple
    upper:tuple
    box_lower:tuple
    box_upper:tuple
    logical_bits:tuple
    facet_width:tuple
    execution_permitted:bool=field(default=False,init=False)

def fast_bounds(prepared,envelopes):
    if type(prepared)is not PreparedDirectedScore or type(envelopes)is not tuple or not 1<=len(envelopes)<=256 or any(type(c)is not TriangleEnvelope or len(c.depths)*2!=prepared.D for c in envelopes):
        raise ValueError('bounded compatible directed triangle batch')
    D=prepared.D;n=len(envelopes);d=D//2
    m=np.asarray(tuple(map(float,prepared.mean))).reshape(d,2);s=np.asarray(tuple(map(float,prepared.scale))).reshape(d,2)
    a=np.asarray(tuple(map(float,prepared.a))).reshape(d,2);l=np.asarray(tuple(map(float,prepared.l))).reshape(d,2);yerr=np.asarray(tuple(map(float,prepared.yerr))).reshape(d,2)
    constant=float(prepared.constant)
    bary=np.stack([c.vertices for c in envelopes]);v=(bary@_SIMPLEX-m[None,:,None,:])/s[None,:,None,:]
    lo=v.min(axis=2);hi=v.max(axis=2);ends=np.roll(v,-1,axis=2);delta=ends-v
    aa=np.sum(a[None,:,None,:]*delta**2,axis=-1);bb=np.sum((2*a[None,:,None,:]*v+l[None,:,None,:])*delta,axis=-1)
    t=np.zeros_like(aa);np.divide(-bb,2*aa,out=t,where=aa>0);t=np.clip(t,0.,1.)
    edges=v+t[...,None]*delta
    st=np.broadcast_to((-.5*l)/np.where(a>0,a,1.),lo.shape)
    st=np.where(a[None]>0,st,(lo+hi)*.5);st=np.clip(st,lo,hi)
    # A supporting lower bound is valid for any finite z, even outside the
    # actual triangle. Include the approximate stationary point clipped to box.
    z=np.concatenate((v,edges,st[:,:,None,:]),axis=2)
    gradient=2*a[None,:,None,:]*z+l[None,:,None,:]
    supports=-np.sum(a[None,:,None,:]*z**2,axis=-1)+np.einsum('nfzc,nfvc->nfzv',gradient,v).min(-1)
    L=supports.max(-1);H=np.sum(a[None,:,None,:]*v**2+l[None,:,None,:]*v,axis=-1).max(-1)
    zl=a[None]*lo**2+l[None]*lo;zh=a[None]*hi**2+l[None]*hi;zs=a[None]*st**2+l[None]*st
    BLo=np.sum(np.minimum(np.minimum(zl,zh),zs),axis=-1);BHi=np.sum(np.maximum(zl,zh),axis=-1)
    # Explicit margin includes admitted point/cell and target normalization
    # error, plus conservative rounding of normalized vertices, converted
    # exact coefficients, gradient/polynomial terms, all candidate trial
    # points (within box), operation count and final score accumulation.
    sizes=np.maximum(abs(lo),abs(hi));err=2*yerr[None]+128*np.finfo(float).eps*np.maximum(1.,sizes)
    localpad=np.sum(abs(l)[None]*err+a[None]*(2*sizes*err+err**2),axis=(1,2))
    b=(sizes+err).reshape(n,D);x=np.array(tuple(map(float,prepared.x)));theta=np.array(tuple(map(float,prepared.theta)))
    if prepared.mode=='raw_diagonal':scale=np.sum(theta[None]*(abs(x)[None]+b)**2,axis=1)
    elif prepared.mode=='cross_diagonal':scale=np.sum(2*abs(theta[:D]*x)[None]*b+theta[D:][None]*b**2,axis=1)
    else:scale=np.sum((2*abs(x)@abs(theta[:D*D].reshape(D,D)))[None]*b+theta[D*D:][None]*b**2,axis=1)
    support_scale=np.sum((6*a[None]*(sizes+err)**2+3*abs(l)[None]*(sizes+err)),axis=(1,2))
    pad=localpad+(1e-10+(128+32*D*D)*np.finfo(float).eps)*np.maximum(1.,scale+support_scale+abs(constant))
    lower=np.nextafter((constant+L.sum(-1)-pad)/D,-np.inf);upper=np.nextafter((constant+H.sum(-1)+pad)/D,np.inf)
    box_lower=np.nextafter((constant+BLo.sum(-1)-pad)/D,-np.inf);box_upper=np.nextafter((constant+BHi.sum(-1)+pad)/D,np.inf)
    if not np.isfinite(np.r_[lower,upper,box_lower,box_upper]).all():raise ValueError('unbounded directed score interval')
    # Never make the triangle control *weaker* than its own conservative box.
    lower=np.maximum(lower,box_lower);upper=np.minimum(upper,box_upper)
    return FastDirectedBounds(tuple(map(float,lower)),tuple(map(float,upper)),tuple(map(float,box_lower)),tuple(map(float,box_upper)),tuple(c.logical_bits for c in envelopes),tuple(tuple(map(float,row))for row in np.maximum(0.,H-L)/D))
