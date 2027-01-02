"""Detached relation-specific FPE rotor and positive-only geometric controls."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from .predictive_geometry_uncertainty import group_weights
INPUT_DIM=128
DIMS=(64,256)
BANDWIDTHS=(.5,1.,2.,4.)
RIDGES=(0.,.01,.1,1.)
SHRINK=(.05,.2,1.)
RAW_RIDGES=(.01,.1,1.,10.)
ROTOR=('rotor_direct','rotor_shrink')
COMPLEX=('fpe_identity','fpe_random','rotor_direct','rotor_shrink','rotor_inverse','complex_gain','complex_add','complex_anchor','complex_full')
EUCLID=('euclid_identity','euclid_shift','chord_identity','chord_shift','euclid_diag','independent_chord_shift')
RAW=('raw_lexical','raw_shift','raw_ridge','raw_psd')
SAME_CONTROLS=tuple(x for x in COMPLEX+EUCLID if x not in ROTOR+('complex_full','independent_chord_shift'))
ALL_CONTROLS=SAME_CONTROLS+('complex_full','independent_chord_shift')+RAW

def inputs(x):
    z=np.asarray(x,float)
    if z.ndim!=2 or z.shape[1]!=INPUT_DIM or not len(z)or not np.isfinite(z).all():raise ValueError('explicit lexical128 feature matrix')
    return z

def phase_bank(width,seed):
    if width not in DIMS:raise ValueError('real feature width')
    return np.random.default_rng(seed).normal(size=(128,INPUT_DIM))[:width//2].copy()

def independent_bank(width,seed):
    if width not in DIMS:raise ValueError('real feature width')
    return np.random.default_rng(seed+19753).normal(size=(256,INPUT_DIM))[:width].copy()

def fpe(x,omega,h):
    z=inputs(x);o=np.asarray(omega,float)
    if o.shape[1]!=INPUT_DIM or len(o)not in (32,128)or not np.isfinite(o).all()or h not in BANDWIDTHS:raise ValueError('fixed phase bank and h')
    phase=(z@o.T)/h
    return np.exp(1j*phase)

def _unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def euclidean(x,omega,*,chord=False,independent=False):
    a=inputs(x);o=np.asarray(omega,float)
    if o.ndim!=2 or o.shape[1]!=INPUT_DIM or not np.isfinite(o).all():raise ValueError('explicit real projection')
    if independent:z=(a@o.T)/np.sqrt(len(o))
    else:
        s=np.where(np.arange(INPUT_DIM)%2,1.,-1.)
        z=np.concatenate((a@o.T,(a*s)@o.T),1)/np.sqrt(2*len(o))
    return _unit(z)if chord else z

def _positive_pair(x,y,g,complex_values=False):
    dtype=np.complex128 if complex_values else np.float64
    a=np.asarray(x,dtype=dtype);b=np.asarray(y,dtype=dtype);gg=np.asarray(g)
    if a.ndim!=2 or a.shape!=b.shape or gg.shape!=(len(a),)or not len(a)or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('explicit positive pairs only')
    return a,b,group_weights(gg)

def unit_complex(z):
    a=np.asarray(z,complex);v=np.abs(a)
    return np.divide(a,v,out=np.ones_like(a),where=v>1e-12)

@dataclass(frozen=True)
class Operator:
    mode:str
    a:np.ndarray
    b:np.ndarray
    def __post_init__(self):
        if self.mode not in COMPLEX+EUCLID+RAW:raise ValueError('operator mode')
        a=np.array(self.a,copy=True);b=np.array(self.b,copy=True)
        if not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('finite operator')
        a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,'a',a);object.__setattr__(self,'b',b)
    @property
    def nbytes(self):return self.a.nbytes+self.b.nbytes
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO33:direct-positive-operator:v1\0'+self.mode.encode())
        for x in (self.a,self.b):
            v=np.ascontiguousarray(x,dtype='<c16'if np.iscomplexobj(x)else'<f8')
            h.update(str(v.shape).encode()+b'\0');h.update(v.tobytes())
        return h.hexdigest()
    def apply(self,x):
        a,b=self.a,self.b;z=np.asarray(x)
        if self.mode in ('fpe_identity','euclid_identity','chord_identity','raw_lexical'):return z
        if self.mode in ('fpe_random','rotor_direct','rotor_shrink','rotor_inverse','complex_gain'):return z*a
        if self.mode in ('complex_add','euclid_shift','chord_shift','independent_chord_shift','raw_shift'):return z+a
        if self.mode=='complex_anchor':return 1+a*(z-1)
        if self.mode=='complex_full':return z*a+b
        if self.mode=='raw_ridge':return z@a+b
        if self.mode=='raw_psd':return z@a
        if self.mode=='euclid_diag':return z*a
        raise AssertionError('mode')

def fit_complex(x,y,g,mode,lam=0.,seed=1):
    a,b,w=_positive_pair(x,y,g,True)
    if mode not in COMPLEX or not np.isfinite(lam)or lam<0 or (np.abs(np.abs(a)-1)>1e-10).any()or(np.abs(np.abs(b)-1)>1e-10).any():raise ValueError('unit positive relation pair')
    q=w@(b*np.conj(a));empty=np.empty(0,complex)
    if mode=='fpe_identity':return Operator(mode,empty,empty)
    if mode=='fpe_random':return Operator(mode,np.exp(1j*np.random.default_rng(seed).uniform(-np.pi,np.pi,a.shape[1])),empty)
    if mode in ('rotor_direct','rotor_shrink','rotor_inverse'):
        r=unit_complex(q+(lam if mode=='rotor_shrink'else 0))
        return Operator(mode,np.conj(r)if mode=='rotor_inverse'else r,empty)
    if mode=='complex_gain':return Operator(mode,(q+lam)/(1+lam),empty)
    if mode=='complex_add':return Operator(mode,(w@(b-a))/(1+lam),empty)
    if mode=='complex_anchor':
        xx=a-1;yy=b-1;den=w@abs(xx)**2+lam
        co=np.divide(w@(yy*np.conj(xx))+lam,den,out=np.ones_like(q),where=den>1e-12)
        return Operator(mode,co,empty)
    if mode=='complex_full':
        mx=w@a;my=w@b;xx=a-mx;yy=b-my;den=w@abs(xx)**2+lam
        co=np.divide(w@(yy*np.conj(xx))+lam,den,out=np.ones_like(q),where=den>1e-12)
        return Operator(mode,co,my-co*mx)
    raise AssertionError('mode')

def fit_real(x,y,g,mode,lam=0.):
    a,b,w=_positive_pair(x,y,g)
    if mode not in EUCLID+RAW or not np.isfinite(lam)or lam<0:raise ValueError('positive-only real control')
    empty=np.empty(0)
    if mode in ('euclid_identity','chord_identity','raw_lexical'):return Operator(mode,empty,empty)
    if mode in ('euclid_shift','chord_shift','independent_chord_shift','raw_shift'):
        return Operator(mode,(w@(b-a))/(1+lam),empty)
    if mode=='euclid_diag':
        v=w@((a-b)**2);scale=max(float(np.mean(v)),1e-12)
        p=1/np.sqrt(np.maximum(v+lam*scale,1e-12));p/=np.sqrt(np.mean(p*p))
        return Operator(mode,p,empty)
    if mode=='raw_ridge':
        mx=w@a;my=w@b;x0=a-mx;y0=b-my
        C=x0.T@(w[:,None]*x0);scale=max(float(np.trace(C)/len(C)),1e-12)
        coef=np.linalg.solve(C+max(lam*scale,1e-12)*np.eye(len(C)),x0.T@(w[:,None]*y0))
        return Operator(mode,coef,my-mx@coef)
    if mode=='raw_psd':
        d=a-b;C=d.T@(w[:,None]*d);ev,U=np.linalg.eigh(C);scale=max(float(np.trace(C)/len(C)),1e-12)
        p=1/np.sqrt(np.maximum(ev+lam*scale,1e-12));p/=np.sqrt(np.mean(p*p))
        return Operator(mode,U*p,empty)
    raise AssertionError('mode')

def score_list(op,query,table,qix,cix,chunk=128):
    """Only supplied candidate IDs. Table prepared once. No global/graph search."""
    q=op.apply(query[qix]);t=np.asarray(table);ci=np.asarray(cix,np.int64);out=[]
    if ci.ndim!=2 or len(ci)!=len(q):raise ValueError('explicit candidate lists')
    if op.mode in ('euclid_diag','raw_psd'):t=op.apply(t)
    for i in range(0,len(q),chunk):
        a=q[i:i+chunk];b=t[ci[i:i+chunk]]
        if op.mode in COMPLEX:
            s=np.einsum('nd,nkd->nk',a,np.conj(b)).real/a.shape[1]
        elif op.mode in ('chord_identity','chord_shift','independent_chord_shift','raw_lexical','raw_shift','raw_ridge'):
            s=np.einsum('nd,nkd->nk',a,b)
        else:
            s=-np.sum((a[:,None]-b)**2,axis=2)
        out.append(s)
    return np.concatenate(out,axis=0)
