"""M451: path-sensitive local receiver fit, not a native learning default.

Model: each rich contact j belongs to branch k=m[j]. For a fixed native
owner/window the differential of somatic conductance with respect to the
raw branch currents is J[n,k]. Fit a detached local receiver using actual
FIT/CAL response deltas, preserving the same contact topology and norm.
The resulting candidate still requires full native counterfactual tests.
"""
from __future__ import annotations
import numpy as np

def design(x, j, mask):
    """Row n,t, column d = J[t,n,branch(d)] * x[t,d]."""
    return (j[..., mask] * x[:,None,:]).reshape(-1,x.shape[-1])

def fit_somatic_receiver(X,J,Y,Xc,Jc,Yc,W0,masks):
    X,J,Y,Xc,Jc,Yc,W0=map(lambda a:np.asarray(a,dtype=np.float64),(X,J,Y,Xc,Jc,Yc,W0))
    masks=np.asarray(masks)
    if W0.ndim!=3:raise ValueError('receiver matrix shape')
    Z,K,D=W0.shape
    if masks.shape!=(Z,D) or masks.dtype.kind not in 'iu' or np.any((masks<0)|(masks>=K)):raise ValueError('explicit single branch contact mask')
    for x,j,y in ((X,J,Y),(Xc,Jc,Yc)):
        if x.ndim!=3 or x.shape[1:]!=(Z,D) or j.ndim!=4 or j.shape[:2]!=(len(x),Z) or j.shape[-1]!=K or y.shape!=j.shape[:3] or len(x)<2 or not all(np.isfinite(v).all() for v in (x,j,y)):raise ValueError('finite paired owner response observations required')
    support=np.arange(K)[None,:,None]==masks[:,None,:]
    if not np.isfinite(W0).all() or np.any(W0[~support]) or np.any(np.linalg.norm(W0,axis=(1,2))<=1e-12):raise ValueError('nonzero finite topology-specific prior')
    A=[design(X[:,z],J[:,z],masks[z])for z in range(Z)]
    B=[design(Xc[:,z],Jc[:,z],masks[z])for z in range(Z)]
    w0=np.stack([W0[z,masks[z],np.arange(D)]for z in range(Z)])
    target=[Y[:,z].ravel()for z in range(Z)]
    cal=[Yc[:,z].ravel()for z in range(Z)]
    def loss(w,mat,ys):return float(sum(np.square(a@v-y).sum()for a,v,y in zip(mat,w,ys))/sum(len(y) for y in ys))
    baseline=loss(w0,B,cal);best=(baseline,None,w0.copy());variants=[]
    for lam in (.0001,.001,.01,.1,1.):
        w=w0.copy()
        for z,(a,y) in enumerate(zip(A,target)):
            # Local cross-branch coupling is represented by the native path
            # Jacobian, not an externally supplied task or token target.
            gram=a.T@a;res=a.T@(y-a@w0[z])
            v=w0[z]+np.linalg.solve(gram+lam*np.eye(D),res)
            norm=np.linalg.norm(v)
            if norm<=1e-12:continue
            w[z]=v*(np.linalg.norm(w0[z])/norm)
        score=loss(w,B,cal);variants.append({'lambda':lam,'fit':loss(w,A,target),'cal':score})
        if score<best[0]-1e-12:best=(score,lam,w.copy())
    out=np.zeros_like(W0)
    for z in range(Z):out[z,masks[z],np.arange(D)]=best[2][z]
    assert np.all(out[~support]==0) and np.allclose(np.linalg.norm(out,axis=(1,2)),np.linalg.norm(W0,axis=(1,2)),rtol=1e-12,atol=1e-12)
    return out,dict(analytic_fit=loss(w0,A,target),analytic_cal=baseline,selected_lambda=best[1],selected_fit=loss(best[2],A,target),selected_cal=best[0],variants=variants)
