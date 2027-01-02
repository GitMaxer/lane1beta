"""Finite directed score difference certificates for one shared reference operator."""
from dataclasses import dataclass
import numpy as np
from .compact_contrastive_operator import D,quantize,decode,fast_score,compress

@dataclass(frozen=True)
class Compact:
    packed:tuple
    bits:tuple
    layout:str
    radii:tuple
    max_ref:float
    numeric_bytes:int
    bound_mode:str
    def __post_init__(self):
        rows=[]
        for a,s,n in self.packed:
            b=np.array(a,copy=True,dtype=np.uint8);b.flags.writeable=False;rows.append((b,float(s),int(n)))
        rr=[]
        for a in self.radii:
            b=np.array(a,copy=True,dtype=float);b.flags.writeable=False;rr.append(b)
        object.__setattr__(self,"packed",tuple(rows));object.__setattr__(self,"radii",tuple(rr))
    def coefficients(self):
        chunks=[decode(p,b)for p,b in zip(self.packed,self.bits)]
        W=chunks[0] if self.layout=='block' else np.stack(chunks[:-1],axis=1).ravel()
        return np.r_[W,chunks[-1]]

def build(theta,layout,bits,bound_mode,importance=None):
    t=np.asarray(theta,float)
    if t.shape!=(D*D+D,) or not np.isfinite(t).all():raise ValueError("known finite operator")
    W=t[:-D].reshape(D,D);p=t[-D:]
    if layout=='block':
        bitvec=(bits,bits);chunks=(W.ravel(),p)
    elif layout=='column':
        if isinstance(bits,int):bitvec=(bits,)*(D+1)
        else:
            if importance is None or bits[0]!='mixed' or bits[1]not in (2,4,6):raise ValueError("FIT importance required")
            order=np.argsort(-np.asarray(importance),kind='stable')
            b=np.full(D,4);b[order[:bits[1]]]=8;bitvec=tuple(map(int,b))+(8,)
        chunks=tuple(W[:,i]for i in range(D))+(p,)
    else:raise ValueError("layout")
    packed=tuple(quantize(v,b)for v,b in zip(chunks,bitvec))
    wc=decode(packed[0],bitvec[0]).reshape(D,D)if layout=='block'else np.stack([decode(a,b)for a,b in zip(packed[:-1],bitvec[:-1])],axis=1)
    pc=decode(packed[-1],bitvec[-1])
    err=np.nextafter(abs(W-wc),np.inf);ep=float(np.nextafter(np.max(abs(p-pc)),np.inf))
    if bound_mode=='block':rad=(np.array([np.max(err)]),)
    elif bound_mode=='row':rad=(np.max(err,axis=1),)
    elif bound_mode=='column':rad=(np.max(err,axis=0),)
    elif bound_mode=='both':rad=(np.max(err,axis=1),np.max(err,axis=0))
    else:raise ValueError("bound mode")
    radii=rad+(np.array([ep]),)
    # Fixed dimensions/layout schema; charge one byte mode, 2-byte mixed mask.
    n=sum(a[0].nbytes+8 for a in packed)+sum(a.nbytes for a in radii)+8+1+(2 if not isinstance(bits,int) else 0)
    return Compact(packed,bitvec,layout,radii,float(np.max(abs(t))),n,bound_mode)

def importance(theta,x,y):
    W=theta[:-D].reshape(D,D)
    gain=[]
    for i in range(D):
        v=W[:,i];a=decode(quantize(v,4),4);b=decode(quantize(v,8),8)
        gain.append(max(0.,np.mean(abs(x),axis=0)@(abs(v-a)-abs(v-b)))*np.mean(abs(y[:,i])))
    return np.asarray(gain)

def certificate(inv,m,k):
    t=m.coefficients();s=fast_score(inv,t)
    if k not in (1,3) or np.any(inv.mask.sum(axis=1)<k):raise ValueError("complete explicit inventory of at least k")
    if np.max(abs(inv.x))>1e6 or np.max(abs(inv.y))>1e6 or np.max(abs(t))>1e6 or not 0<=m.max_ref<=1e6 or not np.isfinite(np.r_[t,*m.radii,m.max_ref]).all() or any(np.any(a<0)for a in m.radii):raise ValueError("finite qualified range")
    if m.bound_mode not in ('block','row','column','both'):raise ValueError("known bound mode")
    order=np.argsort(np.where(inv.mask,s,np.inf),axis=1,kind='stable')[:,:k]
    ok=np.ones(len(s),bool);minimum=np.full(len(s),np.inf);boundmax=0.;comparisons=0
    outside=inv.mask.copy();outside[np.arange(len(s))[:,None],order]=False
    xabs=abs(inv.x);x1=xabs.sum(axis=1)[:,None];yabs=abs(inv.y);y1=yabs.sum(axis=2);y2=(inv.y**2).sum(axis=2)
    guardcoef=max(1.,np.max(abs(t)),m.max_ref)*2**-40
    for j in range(k):
        a=order[:,j];y0=inv.y[np.arange(len(s)),a];d=abs(inv.y-y0[:,None]);d1=d.sum(axis=2)
        p0=abs(inv.y**2-y0[:,None]**2).sum(axis=2)
        if m.bound_mode=='block':e=2*x1*d1*m.radii[0][0]/D
        elif m.bound_mode=='row':e=2*(xabs@m.radii[0])[:,None]*d1/D
        elif m.bound_mode=='column':e=2*x1*(d@m.radii[0])/D
        else:e=np.minimum(2*(xabs@m.radii[0])[:,None]*d1/D,2*x1*(d@m.radii[1])/D)
        e+=p0*m.radii[-1][0]/D
        # Guard subtraction/absolute-feature calculation and both approximate/canonical
        # score computations by total original (not differenced) absolute features.
        A=2*x1*(y1+y1[np.arange(len(s)),a,None])/D+(y2+y2[np.arange(len(s)),a,None])/D
        e=np.nextafter(e+A*guardcoef+2**-100,np.inf)
        gap=s-s[np.arange(len(s)),a,None]
        lb=np.nextafter(gap-e,-np.inf)
        minimum=np.minimum(minimum,np.min(np.where(outside,lb,np.inf),axis=1))
        ok&=np.all((lb>0)|~outside,axis=1)
        comparisons+=int(outside.sum());boundmax=max(boundmax,float(np.max(e)))
    return s,order,ok,minimum,comparisons,boundmax
