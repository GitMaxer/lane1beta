"""Positive-only local lexical diagonal charts with explicit source-query gates."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from .predictive_geometry_uncertainty import group_weights

DIM=128
RIDGES=(.01,.1,1.,10.)
SHRINK=(.25,.5,1.)
TEMPS=(.05,.2,1.)
CONTEXT=('hard','top2','soft')
CONTROLS=('raw','global','static_pool','static_best','static_min','wrong_hard','wrong_top2','wrong_soft')
STEP=1/16
CLIP=4.

def _unit(a):
    x=np.asarray(a,float);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def local_stats(x,y,subgroups=None):
    a=np.asarray(x,float);b=np.asarray(y,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=DIM or not len(a)or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('explicit positive lexical128 pairs')
    w=np.full(len(a),1/len(a))if subgroups is None else group_weights(subgroups)
    return w@((a-b)**2),_unit(w@a)

def fit_stats(x,y,groups,subgroups=None):
    a=np.asarray(x,float);b=np.asarray(y,float);g=np.asarray(groups)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=DIM or not np.isfinite(a).all()or not np.isfinite(b).all()or g.shape!=(len(a),)or not np.issubdtype(g.dtype,np.integer)or len(np.unique(g))<2:raise ValueError('explicit FIT category groups and paired observed rows')
    if subgroups is not None and np.asarray(subgroups).shape!=g.shape:raise ValueError('explicit relation pooling')
    keys=np.unique(g);V=[];C=[];counts=[]
    for k in keys:
        v,c=local_stats(a[g==k],b[g==k],None if subgroups is None else np.asarray(subgroups)[g==k])
        V.append(v);C.append(c);counts.append(int(np.sum(g==k)))
    V=np.stack(V);C=np.stack(C);base=V.mean(0);floor=max(float(base.mean())*1e-8,1e-12)
    return np.maximum(base,floor),np.maximum(V,floor),C,keys.astype(np.int16),counts

def ratio_codes(base,var):
    log=np.log2(np.maximum(np.asarray(var,float),1e-15)/base)
    q=np.round(np.clip(log,-CLIP,CLIP)/STEP).astype(np.int8)
    return q,dict(clipped=int(np.sum(abs(log)>CLIP)),max_log2_error=float(np.max(abs(q.astype(float)*STEP-log))))

@dataclass(frozen=True)
class Book:
    base:np.ndarray
    local:np.ndarray
    centroids:np.ndarray
    scales:np.ndarray
    groups:np.ndarray
    compact:bool
    def __post_init__(self):
        a=np.array(self.base,float,copy=True);b=np.array(self.local,copy=True);c=np.array(self.centroids,copy=True);s=np.array(self.scales,float,copy=True);g=np.array(self.groups,np.int16,copy=True)
        if a.shape!=(DIM,)or g.ndim!=1 or len(g)<2 or len(set(g.tolist()))!=len(g)or b.shape!=(len(g),DIM)or c.shape!=b.shape or not np.isfinite(a).all()or(a<=0).any():raise ValueError('explicit local book')
        if self.compact:
            if b.dtype!=np.int8 or c.dtype!=np.int8 or s.shape!=(len(g),)or not np.isfinite(s).all()or(s<=0).any()or(abs(b.astype(int))>64).any():raise ValueError('bounded compact book')
        elif b.dtype.kind!='f' or c.dtype.kind!='f' or s.size or not np.isfinite(b).all()or(b<=0).any()or not np.isfinite(c).all():raise ValueError('finite exact book')
        for v in (a,b,c,s,g):v.flags.writeable=False
        for n,v in zip(('base','local','centroids','scales','groups'),(a,b,c,s,g)):object.__setattr__(self,n,v)
    @property
    def nbytes(self):return sum(x.nbytes for x in (self.base,self.local,self.centroids,self.scales,self.groups))
    @property
    def static_bytes(self):return self.base.nbytes+self.local.nbytes+self.groups.nbytes
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO35:local-positive-diagonal:v1\0'+bytes([self.compact]))
        for x in (self.base,self.local,self.centroids,self.scales,self.groups):h.update(str(x.shape).encode()+b'\0');h.update(x.tobytes())
        return h.hexdigest()
    def decode(self):
        if self.compact:
            v=self.base[None,:]*np.exp2(self.local.astype(float)*STEP)
            c=_unit(self.centroids.astype(float)*self.scales[:,None])
            return v,c
        return self.local,self.centroids
    def revise(self,group,new_var):
        ix=np.flatnonzero(self.groups==group)
        if len(ix)!=1:raise ValueError('explicit existing chart group')
        j=int(ix[0]);v=np.asarray(new_var,float)
        if v.shape!=(DIM,)or not np.isfinite(v).all()or(v<0).any():raise ValueError('observed variance row')
        local=np.array(self.local,copy=True)
        if self.compact:local[j]=ratio_codes(self.base,v)[0]
        else:local[j]=np.maximum(v,1e-15)
        return Book(self.base,local,self.centroids,self.scales,self.groups,self.compact)

def make_book(stats,compact):
    base,V,C,g,_=stats
    if not compact:return Book(base,V,C,np.empty(0),g,False),{}
    q,err=ratio_codes(base,V);s=np.maximum(np.max(abs(C),axis=1)/127.,1e-12)
    c=np.round(C/s[:,None]).clip(-127,127).astype(np.int8);book=Book(base,q,c,s,g,True)
    _,cd=book.decode();err.update(centroid_min_cos=float(np.min(np.sum(C*cd,axis=1))),centroid_max_abs_error=float(np.max(abs(C-cd))))
    return book,err

def gate(query,centroids,mode,temp=.2):
    q=np.asarray(query,float);c=np.asarray(centroids,float)
    if q.ndim!=2 or q.shape[1]!=DIM or c.ndim!=2 or c.shape[1]!=DIM or not np.isfinite(q).all()or not np.isfinite(c).all()or mode not in CONTEXT or temp not in TEMPS:raise ValueError('source-only gate')
    s=q@c.T;n,k=s.shape
    if mode=='hard':
        w=np.zeros_like(s);w[np.arange(n),np.argmax(s,axis=1)]=1.
        return w
    if mode=='top2':
        ix=np.argsort(-s,axis=1,kind='stable')[:,:2];z=np.take_along_axis(s,ix,axis=1);z=np.exp((z-z.max(1,keepdims=True))/temp);z/=z.sum(1,keepdims=True)
        w=np.zeros_like(s);np.put_along_axis(w,ix,z,axis=1);return w
    z=np.exp((s-s.max(1,keepdims=True))/temp);return z/z.sum(1,keepdims=True)

def precision(v,base,lam):
    if lam not in RIDGES:raise ValueError('predeclared ridge')
    w=1/np.maximum(v+lam*float(np.mean(base)),1e-15);return w/w.mean(axis=-1,keepdims=True)

def weights(book,query,mode,lam,alpha=.5,temp=.2,local_idx=0):
    v,c=book.decode();a=book.base
    if mode=='global':return precision(a,a,lam),None
    if alpha not in SHRINK:raise ValueError('predeclared shrink')
    if mode in CONTEXT or mode.startswith('wrong_'):
        wrong=mode.startswith('wrong_');g=gate(query,c,mode.removeprefix('wrong_'),temp)
        if wrong:g=np.roll(g,1,axis=1)
        V=(1-alpha)*a+alpha*(g@v)
        return precision(V,a,lam),g
    loc=precision((1-alpha)*a[None,:]+alpha*v,a,lam)
    if mode=='static_pool':return loc.mean(0),None
    if mode=='static_best':return loc[local_idx],None
    if mode=='static_min':return loc,None
    raise ValueError('known context/static mode')

def score_delta(delta2,w,mode):
    d=np.asarray(delta2,float);a=np.asarray(w,float)
    if d.ndim!=3 or d.shape[2]!=DIM or not np.isfinite(a).all()or (a<=0).any():raise ValueError('positive weights and explicit lists')
    if mode=='static_min':return -np.min(np.einsum('nkd,md->nkm',d,a),axis=2)
    if a.ndim==1:return -np.einsum('nkd,d->nk',d,a)
    if a.shape!=(len(d),DIM):raise ValueError('per-query context')
    return -np.einsum('nkd,nd->nk',d,a)

def retained_bytes(book,mode):
    # Fixed scalar hyperparameters counted as actual float64; mode selector1B.
    if mode=='raw':return 0
    if mode=='global':return book.base.nbytes+8+1
    if mode.startswith('static_'):return book.static_bytes+16+1+(2 if mode=='static_best'else 0)
    return book.nbytes+24+1
