"""Gram-isometric population transport ranked by cross-context sensitivity."""
from __future__ import annotations
import numpy as np

def eig(a):
    s,v=np.linalg.eigh((a+a.T)/2)
    order=np.argsort(s)[::-1];s=s[order];v=v[:,order]
    for j in range(len(s)):
        if v[np.argmax(abs(v[:,j])),j]<0:v[:,j]*=-1
    return s,v

def compile_maps(F,C,J,codes):
    F=np.asarray(F,float);C=np.asarray(C,float);J=np.asarray(J,float);X=np.asarray(codes,float)
    if F.ndim!=2 or C.ndim!=2 or F.shape[0]!=64 or C.shape[0]!=64 or F.shape[1]+C.shape[1]!=64 or C.shape[1]<8 or J.ndim!=3 or J.shape[0]<2 or J.shape[1]!=C.shape[1] or X.ndim!=2 or X.shape[1]!=64 or len(X)<2 or not all(np.isfinite(a).all() for a in (F,C,J,X)):raise ValueError('bounded arrays and cue complement')
    T=np.c_[F,C]
    if not np.allclose(T.T@T,np.eye(64),atol=1e-10):raise ValueError('orthonormal cue complement')
    Z=X@C;Z-=Z.mean(0);S=Z.T@Z/len(Z)
    amp=np.mean(J@J.transpose(0,2,1),axis=0)/J.shape[2]
    mean=J.mean(0);coherent=mean@mean.T/J.shape[2]
    var=amp-coherent
    stable=amp-2*var
    cv,U=eig(S);av,A=eig(amp);sv,V=eig(stable)
    fix=F@F.T
    out={'fixed':np.eye(64),'amplitude':fix+C@A@U.T@C.T,'stable':fix+C@V@U.T@C.T,'reverse':fix+C@V[:,::-1]@U.T@C.T}
    for R in out.values():
        np.testing.assert_allclose(R.T@R,np.eye(64),atol=1e-10)
        np.testing.assert_allclose(R@F,F,atol=1e-10)
    objectives={}
    for mode,R in out.items():
        Q=C.T@R@C;B=Q@S@Q.T
        objectives[mode]=dict(amplitude=float(np.trace(amp@B)),coherent=float(np.trace(coherent@B)),variation=float(np.trace(var@B)),stable=float(np.trace(stable@B)))
    return out,dict(objectives=objectives,code_eigenvalues=cv.tolist(),amplitude_eigenvalues=av.tolist(),stable_eigenvalues=sv.tolist())
