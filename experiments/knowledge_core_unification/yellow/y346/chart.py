"""Fixed low-rank context chart learned only from paired physical geometry."""
import numpy as np
def fit(A,B,mode='ridge'):
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    if A.shape!=B.shape or A.ndim!=2 or len(A)!=8 or A.shape[1]!=256 or not np.isfinite(A).all() or not np.isfinite(B).all():raise ValueError('eight actual source pairs')
    if mode=='wrong':A=np.roll(A,1,axis=0)
    elif mode not in ('mean','ridge'):raise ValueError('mode')
    a=A.mean(axis=0);b=B.mean(axis=0);X=B-b;Y=(A-a)-X
    C=None if mode=='mean' else np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y)
    return a,b,X,C
def apply(x,chart):
    a,b,X,C=chart;x=np.asarray(x,dtype=float)
    if x.shape!=(256,) or not np.isfinite(x).all():raise ValueError('actual held feature')
    v=x+a-b
    if C is not None:v=v+((x-b)@X.T)@C
    n=float(np.linalg.norm(v));return None if n<=1e-12 else v/n
