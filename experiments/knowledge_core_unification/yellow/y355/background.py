"""Generator-based physical nuisance estimation, no target/future context data."""
import numpy as np
from ..y350.relation import perm
def raw_center(a,seed,ctx):
    a=np.asarray(a,dtype=float)
    if a.shape!=(2,128) or not np.isfinite(a).all():raise ValueError('actual basal')
    a=a-a.mean(axis=1,keepdims=True)
    return np.stack([a[z,perm(seed,z,ctx)] for z in range(2)])
def fit(A,B,C,seed):
    A,B,C=[np.asarray(v,dtype=float) for v in (A,B,C)]
    if not all(v.shape==(2,128) and np.isfinite(v).all() for v in (A,B,C)):raise ValueError('actual generator geometry')
    eye=np.eye(128);n=[];res=[]
    for z in range(2):
        L=np.concatenate((eye[perm(seed,z,'B')]-eye,eye[perm(seed,z,'C')]-eye));b=np.concatenate((B[z]-A[z],C[z]-A[z]))
        v=np.linalg.solve(L.T@L+.001*eye,L.T@b);v-=v.mean();n.append(v);res.append(float(np.linalg.norm(L@v-b)))
    return np.stack(n),res
def apply(a,n,seed,ctx,wrong=False):
    x=raw_center(a,seed,ctx);use={'D':'E','E':'D'}.get(ctx,ctx) if wrong else ctx
    v=x+np.stack([n[z]-n[z,perm(seed,z,use)] for z in range(2)]);u=v.reshape(-1);length=float(np.linalg.norm(u));return None if length<=1e-12 else u/length
