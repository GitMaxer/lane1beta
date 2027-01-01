"""Low-cost antisymmetric path transport.

Instead of materializing the 2016 wedge coordinates and a 64x2016 matrix,
use separable determinant channels. Independent signed-permuted Walsh
projections yield strictly antisymmetric bilinear features in 64D:
  d_i=(H D A)_i (H E B)_i - (H D B)_i (H E A)_i.
No external answer/role-token map. Energy and angle matched to other arms.
Detached tests use actual historical physical rows; not native speed/quality.
"""
import numpy as np
from .wave23_actual_path_geometry import unit,tangent,UP,require

def fwht(x):
    v=np.asarray(x,float).copy();n=len(v);require(n==64,'native 64D')
    s=1
    while s<n:
        w=v.reshape(-1,2*s);a=w[:,:s].copy();b=w[:,s:].copy()
        w[:,:s]=a+b;w[:,s:]=a-b;s*=2
    return v/np.sqrt(n)

def parameters(seed):
    rng=np.random.default_rng(seed)
    R=rng.normal(size=(64,len(UP[0])))/np.sqrt(64)
    P=np.linalg.qr(rng.normal(size=(64,64)))[0];Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    Walsh=tuple((rng.permutation(64),rng.choice([-1.,1.],size=64),rng.permutation(64),rng.choice([-1.,1.],size=64))for _ in range(4))
    return R,P,Q,Walsh

def walsh_d(a,b,p):
    ix,s,jx,t=p
    u=fwht(a[ix]*s);v=fwht(b[jx]*t);w=fwht(b[ix]*s);z=fwht(a[jx]*t)
    return u*v-w*z

def carrier(a,b,mode,pars,angle):
    a=unit(a);b=unit(b);c=unit(a+b);R,P,Q,W=pars
    if mode=='static':return c
    if mode=='weighted':d=a-b
    elif mode=='wedge':d=R@(np.outer(a,b)-np.outer(b,a))[UP]
    elif mode=='role_block':d=P@a+Q@b
    elif mode=='rank2_wedge':d=(P@a)*(Q@b)-(P@b)*(Q@a)
    elif mode=='walsh_wedge1':d=walsh_d(a,b,W[0])
    elif mode=='walsh_wedge4':d=sum(walsh_d(a,b,p)for p in W)/2.
    elif mode=='symmetric_sham':d=R@(np.outer(a,b)+np.outer(b,a))[UP]
    else:raise ValueError('unknown transport')
    z=np.cos(angle)*c+np.sin(angle)*tangent(c,d)
    require(abs(np.linalg.norm(z)-1)<1e-10 and abs(float(z@c)-np.cos(angle))<1e-10,'matched carrier angle and energy')
    return z

# Leading feature projection arithmetic, excludes common 64D normalization,
# tangent projection, role lookup and native computation. Walsh scaling,
# sign/permutation and array memory costs separately matter in implementation.
COST=dict(weighted=dict(products=0,adds=64),wedge=dict(products=64*2016+2*2016,adds=64*2015+2016),role_block=dict(products=2*64*64,adds=2*64*63+64),rank2_wedge=dict(products=4*64*64+128,adds=4*64*63+64),walsh_wedge1=dict(products=128,adds=4*64*6+64),walsh_wedge4=dict(products=512,adds=4*(4*64*6+64)+3*64),symmetric_sham=dict(products=64*2016+2*2016,adds=64*2015+2016))
