"""Experimental, bounded candidate reader: never a factual HKB authority.
Three 64-coordinate ingress layouts; eight learned memory pages with 32 or
64 coefficients per class; gates do not change the stored input in B/C.
No target labels accepted by the read API. Pages are evaluated lazily.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from time import perf_counter
from hashlib import sha256
from ziwago.core.harmonic_microzones import rotate

ARMS=('embedded','external','factorized')
WIDTHS=(256,512)
PAGE_COUNT=8
N_CLASSES=3
SLOTS=(24,24,16)
def unit(x):
    x=np.asarray(x,dtype=np.float64)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(n,1e-12)

@dataclass(frozen=True)
class Frame:
    h: np.ndarray
    mode: str
    def __post_init__(self):
        a=np.array(self.h,dtype='<f8',copy=True)
        if a.shape!=(64,) or not np.isfinite(a).all() or self.mode not in ARMS:
            raise ValueError('finite 64D frame and declared architecture')
        object.__setattr__(self,'h',np.frombuffer(a.tobytes(),dtype='<f8'))
    @property
    def digest(self): return sha256(self.h.tobytes()).hexdigest()

class Geometry:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.perm=tuple(rng.permutation(64) for _ in range(3))
        self.sign=tuple(rng.choice((-1.,1.),64) for _ in range(3))
        self.proj=tuple(np.linalg.qr(rng.normal(size=(64,d)))[0] for d in SLOTS)
        self.lift=tuple((rng.permutation(64),rng.choice((-1.,1.),64)) for _ in range(3))
        self.shifts=tuple(np.full(8,s,dtype=int) for s in (0,67,139))
        self.page_perms=tuple(rng.permutation(64) for _ in range(8))
        self.page_sign=tuple(rng.choice((-1.,1.),64) for _ in range(8))
        self.width_index=tuple(rng.permutation(64) for _ in range(8))
    def frame(self,roles,mode):
        # Common independently observed constituent vectors, no class.
        a=np.array(roles,dtype=np.float64)
        if a.shape!=(3,64) or not np.isfinite(a).all():raise ValueError('three observed role fields')
        a=unit(a)
        if mode=='embedded':
            # Stock HMT 8 x 8 local harmonic projections and exact cyclic
            # rotation; the composed bundle is a proposed local comparator.
            h=unit(sum(rotate(x.reshape(8,8),s).reshape(64) for x,s in zip(a,self.shifts)))
        elif mode=='external':
            # Reversible role-bound transforms before (lossy) superposition.
            h=unit(sum(x[p]*s for x,p,s in zip(a,self.perm,self.sign)))
        elif mode=='factorized':
            # Equal 64 total persistent coordinates. Three compact blocks;
            # dimensionality reduction itself is lossy, not an inverse.
            h=np.concatenate([unit(x@p)/np.sqrt(3) for x,p in zip(a,self.proj)])
        else:raise ValueError(mode)
        return Frame(h,mode)
    def feature(self,frame,i,width):
        h=frame.h
        if not 0<=i<8 or width not in WIDTHS:raise ValueError('page or width')
        if frame.mode=='embedded':
            v=h[8*i:8*(i+1)]
            # 8 linear and all 56 directed off-diagonal quadratic features;
            # strong nonlinear local chart with identical stored coefficients.
            f=np.concatenate([v,np.outer(v,v)[~np.eye(8,dtype=bool)]*np.sqrt(8)])
        elif frame.mode=='external':
            v=h[self.page_perms[i]]*self.page_sign[i]
            # First page linear, others mix direct and reversible-shifted
            # binding. Full ingress vector retained, every page sees all 64D.
            f=v if i==0 else v+np.sqrt(64)*v*np.roll(v,i*7)
        else:
            a,b,c=np.split(h,[24,48])
            u=[]
            for x,(p,s) in zip((a,b,c),self.lift):
                # Signed periodic extension: no stored expansion or separate
                # trainable parameter. Only requested page uses this scratch.
                u.append(unit(np.resize(x,64)[p]*s))
            a,b,c=u
            # Local pages and compositional bridges. Binding of bipolar role
            # sign keys is invertible; continuous multiplication itself is
            # not claimed to be lossless. Keep roles in immutable frame.
            f=(a,b,c,a+b+8*a*b,a+c+8*a*c,b+c+8*b*c,
               a+b+c,a+b+c+8*(a*b+b*c+c*a))[i]
        return unit(f[self.width_index[i][:width//8]])
    def features(self,frames,width):
        return np.stack([[self.feature(f,i,width) for i in range(8)]for f in frames])
    def factors_roundtrip(self,frame):
        if frame.mode!='factorized':raise ValueError('role-local only')
        return np.concatenate(np.split(frame.h,[24,48]))

def ridge(x,y,lam=.10):
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)

class Reader:
    def __init__(self,geometry,mode,width,weights,gate):
        self.geo=geometry;self.mode=mode;self.width=width
        self.weights=np.asarray(weights,dtype=np.float32)
        self.gate=np.asarray(gate,dtype=np.float32)
        if self.weights.shape!=(8,width//8,3) or self.gate.shape!=(65,8):
            raise ValueError('fixed page budget')
        self.weights.setflags(write=False);self.gate.setflags(write=False)
    @classmethod
    def fit(cls,geo,mode,width,fit,labels,cal,cal_labels):
        if len(fit)!=len(labels) or len(cal)!=len(cal_labels):raise ValueError('witness count')
        # Y is an observed state label, not a token ID. Gate learns predictive
        # reliability of individual experts on independent CAL groups.
        x=geo.features(fit,width);y=np.eye(3)[labels]
        w=np.stack([ridge(x[:,i],y) for i in range(8)])
        z=geo.features(cal,width)
        pred=np.einsum('npd,pdc->npc',z,w)
        target=np.eye(3)[cal_labels]
        # Smooth loss rather than selecting a zone from a correct test class.
        quality=-np.sum((pred-target[:,None,:])**2,axis=-1)
        h=np.stack([f.h for f in cal]);g=ridge(np.c_[h,np.ones(len(h))],quality,.5)
        return cls(geo,mode,width,w,g)
    def route(self,frame,k=3,energy=1.,ado=0.,policy='adaptive'):
        if frame.mode!=self.mode or not 1<=k<=8 or not np.isfinite([energy,ado]).all():
            raise ValueError('invalid route')
        # Chemistry affects budget-weight tradeoff only; no target or role
        # label. All arms see identical energy/adenosine values.
        z=np.r_[frame.h,1.]@self.gate
        if policy=='uniform':z=np.zeros(8)
        elif policy=='permuted':z=z[[3,6,1,7,0,2,5,4]]
        elif policy!='adaptive':raise ValueError(policy)
        cost=np.ones(8) if self.mode!='factorized' else np.array([1.,1.,1.,1.5,1.5,1.5,1.4,1.8])
        z=z-.15*max(0.,1.-float(energy)+float(ado))*cost
        idx=np.argsort(-z,kind='stable')[:k]
        weight=np.exp(2*(z[idx]-np.max(z[idx])))
        return idx,weight/weight.sum()
    def read(self,frame,k=3,energy=1.,ado=0.,policy='adaptive'):
        idx,g=self.route(frame,k,energy,ado,policy)
        res=np.zeros((8,3))
        for i,a in zip(idx,g):
            # Only selected pages materialized, not dense all-pairs.
            res[i]=(self.geo.feature(frame,int(i),self.width)@self.weights[i])*a
        return res,idx,g
    @property
    def nbytes(self):return self.weights.nbytes+self.gate.nbytes
