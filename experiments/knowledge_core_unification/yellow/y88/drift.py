"""Training-source-only drift estimation diagnostic, no source authority."""
import numpy as np
def pred(X,Q,T,mode):
 X=np.asarray(X,np.float64);Q=np.asarray(Q,np.float64);T=np.asarray(T,np.float64)
 if X.shape!=Q.shape or X.ndim!=2 or T.ndim!=2 or T.shape[1]!=X.shape[1]or not all(np.isfinite(a).all()for a in (X,Q,T)):raise ValueError("actual paired source features")
 D=Q-X
 if mode=="identity":return T.copy()
 if mode=="mean":return T+D.mean(0)
 if mode in ("ridge01","ridge1"):
  lam=.01 if mode=="ridge01"else .1
  A=X-X.mean(0);Z=T-X.mean(0);mu=D.mean(0);K=A@A.T
  return T+mu+(Z@A.T)@np.linalg.solve(K+lam*np.eye(len(A)),D-mu)
 if mode=="block_mean":
  # independent source-derived block shifts, not a held target fit
  return T+np.concatenate([D[:,:384].mean(0),D[:,384:512].mean(0),D[:,512:].mean(0)])
 raise ValueError(mode)
