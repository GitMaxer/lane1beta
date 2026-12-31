"""M93 local microfield assignment from independent measured branch voltage.
Equal-sized source-coordinate slots, shared teacher fixed. No class/output
labels; balance unique partition or overlapping sparse context diagnostic.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
def score(x,targets):
    x=np.asarray(x,float);y=np.asarray(targets,float)
    if x.ndim!=2 or y.ndim!=3 or y.shape[1]!=len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('paired local TRAIN evidence')
    xc=x-x.mean(0);xn=np.linalg.norm(xc,axis=0);out=[]
    for group in y:
        yc=group-group.mean(0);yn=np.linalg.norm(yc,axis=0);corr=(xc.T@yc)/np.maximum(xn[:,None]*yn[None,:],1e-12);out.append(np.sum(corr*corr,axis=1))
    return np.asarray(out)
def allocate(s,*,overlap=False):
    s=np.asarray(s,float)
    if s.ndim!=2 or not np.isfinite(s).all() or s.shape[1]%s.shape[0]:raise ValueError('equal rich slot budget')
    k,d=s.shape;b=d//k
    if overlap:return np.stack([np.argsort(v)[::-1][:b] for v in s])
    slots=np.repeat(s,b,axis=0);i,j=linear_sum_assignment(-slots);order=np.empty(d,dtype=int);order[i]=j
    return order.reshape(k,b)
