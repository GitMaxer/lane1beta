"""Detached width-conserved *initialization* reference, never installs into native.
Shares a 128×256 binding basis across widths while retaining zero-sum per-group
variation. Separate temporal seed prevents width-dependent random draw coupling.
Float64 reference only; exposed actual reads are used for diagnostics, not training.
"""
from __future__ import annotations
import numpy as np
import hashlib

BIND=128; VEC=256; LATENT=128

def require(v,msg):
 if not v:raise ValueError(msg)

def _random(seed,label):
 require(type(seed)is int and 0<=seed<2**63,'bounded seed')
 n=int.from_bytes(hashlib.sha256(f'width-basis-v1:{seed}:{label}'.encode()).digest()[:16],'little')
 return np.random.default_rng(n)

def _owned(a):
 a=np.ascontiguousarray(a,dtype=np.float64)
 return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

def initialize(width:int,seed:int):
 """Return immutable basis B, group encoders E, independent temporal T.
 E_g = B/G + (Z_g-mean Z)/sqrt(128 G). Under independent standard normal
 draws with B variance 1/128, each E_g has variance 1/(128 G); their sum
 remains B. The last row-group corrects only numerical residual in sum.
 No promise that row-specific E is portable across shapes or learned models.
 """
 require(type(width)is int and 128<=width<=4096 and width%128==0,'positive whole 128-cell groups')
 g=width//BIND;B=_random(seed,'binding').standard_normal((BIND,VEC))/np.sqrt(BIND)
 T=_random(seed,'temporal').standard_normal((VEC,LATENT))/np.sqrt(VEC)
 Z=_random(seed,f'group-residual-{g}').standard_normal((g,BIND,VEC));E=B[None]/g+(Z-Z.mean(0))/np.sqrt(width)
 if g>1:E[-1]=B-E[:-1].sum(0)
 else:E[0]=B
 return _owned(B),_owned(E.reshape(width,VEC)),_owned(T)

def reduced_basis(E):
 a=np.asarray(E);require(a.dtype==np.float64 and a.ndim==2 and a.shape[1]==VEC and 128<=a.shape[0]<=4096 and a.shape[0]%128==0 and np.isfinite(a).all(),'exact float64 width domain');return a.reshape(-1,BIND,VEC).sum(0)

def binding(u,prior,basis):
 u=np.asarray(u);prior=np.asarray(prior);basis=np.asarray(basis)
 require(u.dtype==prior.dtype==basis.dtype==np.float64 and u.shape==prior.shape==(64,) and basis.shape==(128,256),'float64 feature domain')
 require(np.isfinite(u).all() and np.isfinite(prior).all() and np.isfinite(basis).all(),'finite feature')
 # Native onset trace is normalized or zero; allow gain-reduced bounded traces.
 require(np.max(np.abs(u))<=1.000001 and np.max(np.abs(prior))<=1.000001 and np.linalg.norm(u)<=1.000001 and np.linalg.norm(prior)<=1.000001 and np.max(np.abs(basis))<=16.,'bounded trace and basis')
 s=(np.concatenate((u,prior))@basis)**2;norm=float(np.linalg.norm(s));require(np.isfinite(norm) and np.isfinite(s).all(),'finite represented binding');return s/max(norm,1e-12)
