"""Isometric, confidence-bearing triad transport to native 64D cue tangent.

Fixed-angle unit directions collapse different posterior concentrations on
one simplex ray. Use two orthonormal contrasts and the local polar isometry
of the projection into the actual cue tangent, retaining radial uncertainty.
Norm preserved; zero-information posterior = exact stock. A rotation fixing
all raw cues commutes with the polar construction, preserving full Gram for
sham including variable gains. No teacher ID, native hook or claim of semantics.
"""
import numpy as np
from ..hkb.contract import require

H=np.array([[1/np.sqrt(2),1/np.sqrt(6)],[-1/np.sqrt(2),1/np.sqrt(6)],[0.,-2/np.sqrt(6)]])
RADIUS=float(np.sqrt(2/3))

def basis(seed):
    require(type(seed) is int and 0<=seed<2**32,'frozen basis seed')
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((64,2)))[0]

def tangent(x,b,*,minimum_singular=.1):
    x=np.asarray(x,float);b=np.asarray(b,float);require(x.shape==(64,) and b.shape==(64,2) and np.isfinite(x).all() and np.isfinite(b).all(),'finite cue and basis')
    n=np.linalg.norm(x);require(np.isfinite(n) and n>1e-12 and np.max(np.abs(b.T@b-np.eye(2)))<1e-9,'nonzero cue and orthonormal basis')
    u=x/n;z=b-np.outer(u,u@b);w,v=np.linalg.eigh(z.T@z)
    if np.min(w)<minimum_singular**2:return None
    t=z@((v*(1/np.sqrt(w)))@v.T)
    require(np.max(np.abs(t.T@t-np.eye(2)))<1e-9 and np.max(np.abs(u@t))<1e-9,'tangent polar isometry')
    return t,u,n

def transmit(x,b,p,*,gain_max=.35):
    require(type(gain_max) is float and 0<gain_max<1,'fixed gain cap')
    raw=np.asarray(x);base=np.asarray(b,float);require(raw.shape==(64,) and np.isfinite(raw).all() and base.shape==(64,2) and np.isfinite(base).all(),'finite cue geometry')
    p=np.asarray(p,float);require(p.shape==(3,) and np.isfinite(p).all() and min(p)>=0 and max(p)<=1 and abs(p.sum()-1)<1e-10,'valid posterior simplex')
    z=(p-1/3)@H;g=gain_max/RADIUS
    if np.linalg.norm(z)<=1e-15:return 'zero_information',np.array(x,copy=True),dict(gain=0.,execution_permitted=False)
    t=tangent(x,b)
    if t is None:return 'degenerate_cue_tangent',None,None
    q,u,n=t;s=g*z;dose=float(np.linalg.norm(s));require(dose<=gain_max+1e-10,'gain cap')
    output=n*(np.sqrt(1-dose*dose)*u+q@s);require(abs(np.linalg.norm(output)-n)<=1e-9*n,'norm parity')
    return 'inferred_transport',output,dict(gain=dose,angle=float(np.arcsin(dose)),execution_permitted=False)

def recover(x,b,y,*,gain_max=.35,tolerance=1e-7):
    """Diagnostic inverse of the carrier only, never factual reconstruction."""
    t=tangent(x,b)
    if t is None:return None
    q,u,n=t;y=np.asarray(y,float);require(y.shape==(64,)and np.isfinite(y).all(),'delivered cue')
    if abs(np.linalg.norm(y)-n)>tolerance*n:return None
    z=q.T@(y/n)*RADIUS/gain_max;p=H@z+1/3
    if min(p)<-tolerance or max(p)>1+tolerance or abs(p.sum()-1)>tolerance:return None
    p=np.maximum(p,0.);p=p/p.sum();status,v,_=transmit(x,b,p,gain_max=gain_max)
    if v is None or np.linalg.norm(v-y)>tolerance*n:return None
    return p
