"""M432 frozen local dendritic bridge: ridge update around analytic prior.
FIT branch-drive measurements only, CAL selects fixed ridge strength under
same Frobenius budget and hard one-branch-per-contact mask. No native weight
write here; returns detached candidate, never a deployment permit.
"""
import numpy as np

def ridge_bridge(X,Y,Xc,Yc,W0,masks):
    X,Y,Xc,Yc,W0=map(np.asarray,(X,Y,Xc,Yc,W0));masks=np.asarray(masks)
    if W0.ndim!=3 or masks.shape!=(W0.shape[0],W0.shape[2])or masks.dtype.kind not in 'iu' or np.any((masks<0)|(masks>=W0.shape[1])):raise ValueError('explicit single-branch source contact mask required')
    Z,K,D=W0.shape
    if X.ndim!=3 or Xc.ndim!=3 or X.shape[1:]!=(Z,D)or Xc.shape[1:]!=(Z,D)or Y.shape!=(len(X),Z,K)or Yc.shape!=(len(Xc),Z,K)or min(len(X),len(Xc))<2 or not all(np.isfinite(v).all()for v in(X,Y,Xc,Yc,W0)):raise ValueError('finite independent paired branch-drive panels required')
    mask=np.arange(K)[None,:,None]==masks[:,None,:]
    if np.any(W0[~mask]!=0.)or np.any(np.linalg.norm(W0,axis=(1,2))<=1e-12):raise ValueError('prior must have supported nonzero bounded branch topology')
    def loss(W,x,y):return float(np.mean((np.einsum('nzd,zkd->nzk',x,W)-y)**2))
    base=loss(W0,Xc,Yc);variants=[];best=(base,None,W0.copy())
    for lam in (.0001,.001,.01,.1,1.):
        W=W0.copy()
        for z in range(len(W)):
            for k in range(W.shape[1]):
                j=np.flatnonzero(masks[z]==k);A=X[:,z,j];w=W0[z,k,j];d=Y[:,z,k]-A@w
                if len(j):W[z,k,j]=w+np.linalg.solve(A.T@A+lam*np.eye(len(j)),A.T@d)
            n=np.linalg.norm(W[z]);W[z]*=np.linalg.norm(W0[z])/max(n,1e-12)
        score=loss(W,Xc,Yc);variants.append(dict(lambda_=lam,fit=loss(W,X,Y),cal=score))
        if score<best[0]-1e-12:best=(score,lam,W.copy())
    assert np.all(best[2][~mask]==0) and np.allclose(np.linalg.norm(best[2],axis=(1,2)),np.linalg.norm(W0,axis=(1,2)),atol=1e-6,rtol=1e-6)
    return best[2],dict(analytic_fit=loss(W0,X,Y),analytic_cal=base,selected_lambda=best[1],selected_fit=loss(best[2],X,Y),selected_cal=best[0],variants=variants)
