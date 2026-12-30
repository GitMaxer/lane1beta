"""Detached D64 binding selection. No stateful/physical path or answer lookup."""
from __future__ import annotations
import numpy as np
import math

D=64;K=8;BLOCKS=8;S=np.float32(np.sqrt(8));MAP_SCALE=np.float32(8)
ROLES=('AGENT','ACTION','RECIPIENT','OBJECT')
ARMS=('native_style','map','octonion','vtb','orthogonal_vtb')


def require(c,m):
    if not c:raise ValueError(m)


def vec(x):
    x=np.asarray(x,dtype=np.float32)
    require(x.shape==(64,) and np.all(np.isfinite(x)),'finite D64 value')
    return x


def unit(x):
    x=vec(x);norm=np.linalg.norm(x.astype(np.float64))
    require(norm>0,'nonzero source')
    return (x/norm).astype(np.float32)


def conj(x):
    y=x.copy();y[...,1:]*=-1;return y


def cd_reference(a,b):
    """Standard Cayley–Dickson recursion, used only to compile basis table."""
    if len(a)==1:return a*b
    n=len(a)//2;p,q=a[:n],a[n:];r,s=b[:n],b[n:]
    return np.concatenate([cd_reference(p,r)-cd_reference(conj(s),q),cd_reference(s,p)+cd_reference(q,conj(r))])


def compile_cd():
    # output[k] = sum_i sign[k,i] * a[i] * b[j[k,i]]; exactly one
    # multiplication for each (k,i), i.e. 64 terms per block, not 512 dense.
    e=np.eye(K,dtype=np.int8);J=np.zeros((K,K),dtype=np.uint8);Z=np.zeros((K,K),dtype=np.int8)
    for i in range(K):
        for j in range(K):
            v=cd_reference(e[i],e[j]);k=int(np.flatnonzero(v)[0]);require(abs(int(v[k]))==1 and Z[k,i]==0,'basis multiplication table')
            J[k,i]=j;Z[k,i]=v[k]
    require(np.all(Z!=0),'complete multiplication table')
    J.setflags(write=False);Z.setflags(write=False)
    return J,Z
J,Z=compile_cd()


def cd(a,b):
    a=np.asarray(a,dtype=np.float32);b=np.asarray(b,dtype=np.float32)
    require(a.shape==b.shape and a.shape[-1]==K,'local octonion shapes')
    return (a[...,None,:]*b[...,J]*Z).sum(axis=-1,dtype=np.float32)


# D64 adaptation of native role_vsa block transpositions, shifts 0,64,128,192
# scaled from 256 to 8, role-indexed balanced sign masks. Not stock operator.
BLOCK_PERM=((1,0,2,3,4,5,6,7),(2,1,0,3,4,5,6,7),(3,1,2,0,4,5,6,7),(4,1,2,3,0,5,6,7))
SHIFTS=(0,2,4,6)
TRIPLES=((0,3,1),(1,4,2),(2,5,3),(3,0,4))
ADDR=np.arange(D,dtype=np.int32)
MASK=tuple((1-2*(((ADDR>>a)^(ADDR>>b)^(ADDR>>c))&1)).astype(np.int8).reshape(K,K) for a,b,c in TRIPLES)


def native_bind(x,role_i):
    require(type(role_i) is int and 0<=role_i<4,'fixed native-style role')
    a=vec(x).reshape(K,K);return (np.roll(a[list(BLOCK_PERM[role_i])],SHIFTS[role_i],axis=1)*MASK[role_i]).reshape(D)


def native_unbind(c,role_i):
    require(type(role_i) is int and 0<=role_i<4,'fixed native-style role')
    a=vec(c).reshape(K,K)*MASK[role_i]
    a=np.roll(a,-SHIFTS[role_i],axis=1);out=np.empty_like(a)
    for i,j in enumerate(BLOCK_PERM[role_i]):out[j]=a[i]
    return out.reshape(D)


def vtb_matrix(y):
    return S*vec(y).reshape(K,K)


def orth_matrix(y):
    # QR role construction from supplied source key, deterministic signs of R
    # diagonal. No extra learned or persistent 64×64 matrix. Diagnostic only.
    a=vec(y).reshape(K,K)
    q,r=np.linalg.qr(a.astype(np.float64))
    # Singular raw role key is allowed for this fixed-role QR control. QR's
    # complement is implementation-dependent when rank-deficient; it does not
    # make the original key invertible. Report conditioning of raw VTB.
    q*=np.where(np.diag(r)<0,-1.,1.)
    return q.astype(np.float32)


def bind(mode,x,y,role_i=None):
    """Role key y transforms value x. Continuous arms accept any finite key."""
    x=vec(x);y=vec(y)
    if mode=='native_style':return native_bind(x,role_i)
    if mode=='map':return MAP_SCALE*x*y
    if mode=='octonion':return (S*cd(y.reshape(K,K),x.reshape(K,K))).reshape(D)
    if mode=='vtb':return (x.reshape(K,K)@vtb_matrix(y).T).reshape(D)
    if mode=='orthogonal_vtb':return (x.reshape(K,K)@orth_matrix(y).T).reshape(D)
    raise ValueError('unknown binding')


def adjoint(mode,c,y,role_i=None):
    """Decode the value, holding the role key known. Only orthogonal maps exact generally."""
    c=vec(c);y=vec(y)
    if mode=='native_style':return native_unbind(c,role_i)
    if mode=='map':return MAP_SCALE*c*y
    if mode=='octonion':return (S*cd(conj(y.reshape(K,K)),c.reshape(K,K))).reshape(D)
    if mode=='vtb':return (c.reshape(K,K)@vtb_matrix(y)).reshape(D)
    if mode=='orthogonal_vtb':return (c.reshape(K,K)@orth_matrix(y)).reshape(D)
    raise ValueError('unknown adjoint')


def reverse_adjoint(mode,c,x):
    """Bilinear arms only: recover the key given a known value via right adjoint."""
    c=vec(c);x=vec(x)
    if mode=='map':return MAP_SCALE*c*x
    if mode=='octonion':return (S*cd(c.reshape(K,K),conj(x.reshape(K,K)))).reshape(D)
    if mode=='vtb':return (S*c.reshape(K,K).T@x.reshape(K,K)).reshape(D)
    raise ValueError('reverse key adjoint not defined as linear map')


def spectrum(mode,y,role_i=None):
    """Spectrum of exact role transformation, or of raw VTB in VTB arm."""
    y=vec(y)
    if mode in ('native_style','orthogonal_vtb'):return np.ones(D,dtype=np.float64)
    if mode=='map':return np.abs(MAP_SCALE*y.astype(np.float64))
    if mode=='octonion':return np.repeat(float(S)*np.linalg.norm(y.astype(np.float64).reshape(K,K),axis=1),K)
    if mode=='vtb':return np.tile(np.linalg.svd(vtb_matrix(y).astype(np.float64),compute_uv=False),K)
    raise ValueError('unknown spectrum')


def guarded_inverse(mode,c,y,role_i=None):
    """Diagnostic exact-ish inverse, deliberately *not* used for primary cleanup.

    Return None on ill-conditioned/too small singular values, no pseudoinverse.
    """
    c=vec(c);y=vec(y);sv=spectrum(mode,y,role_i)
    if sv.min()<.05 or sv.max()/sv.min()>20:return None
    if mode in ('native_style','orthogonal_vtb'):return adjoint(mode,c,y,role_i)
    if mode=='map':return (c/(MAP_SCALE*y)).astype(np.float32)
    if mode=='octonion':return (adjoint(mode,c,y).reshape(K,K)/(8*(y.reshape(K,K)**2).sum(axis=1,keepdims=True))).reshape(D)
    if mode=='vtb':return np.linalg.solve(vtb_matrix(y).astype(np.float64),c.reshape(K,K).astype(np.float64).T).T.reshape(D).astype(np.float32)
    raise ValueError('unknown inverse')


def relative_error(a,b):
    a=vec(a).astype(np.float64);b=vec(b).astype(np.float64)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))


def cosine(a,b):
    a=vec(a).astype(np.float64);b=vec(b).astype(np.float64)
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return None if n==0 else float(np.clip(np.dot(a,b)/n,-1,1))
