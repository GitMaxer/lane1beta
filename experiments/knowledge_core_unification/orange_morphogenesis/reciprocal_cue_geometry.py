"""M139 measured reciprocal transition constraint on native 64D cues.
Order-aware antisymmetric HDC wedge and paired even/odd regularization.
Single cue at inference; reciprocal cooccurrences are actual TRAIN
recordings, not fabricated counterfactual physical targets.
"""
import numpy as np
from .local_dendritic_intervention import unit

def wedge_feature(views,seed=139):
    a=np.asarray(views,float)
    if a.ndim!=2 or a.shape[1]!=64 or not len(a) or not np.isfinite(a).all():raise ValueError('finite native token views')
    a=np.stack([unit(z) for z in a]);rng=np.random.default_rng(seed);perm=rng.permutation(64);s=rng.choice((-1.,1.),size=64);b=a[:,perm]*s
    z=np.zeros(64)
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            z+=(a[i]*b[j]-a[j]*b[i])/(j-i)
    return unit(z)

def fit(x,y,pairs,*,ridge,beta):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=64 or y.ndim!=2 or len(x)!=len(y) or y.shape[1]%2 or ridge<=0 or beta<0 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('qualified paired source features')
    a=np.c_[x,np.ones(len(x))];half=y.shape[1]//2;D=[np.empty((0,a.shape[1])),np.empty((0,a.shape[1]))]
    if pairs:
        i,j=np.asarray(pairs,int).T
        if np.any(i==j) or np.any(i<0) or np.any(j<0) or np.any(i>=len(x)) or np.any(j>=len(x)):raise ValueError('distinct observed reciprocal rows')
        D=[a[i]-a[j],a[i]+a[j]]
    ret=[]
    for part,t in enumerate((y[:,:half],y[:,half:])):
        q=D[part];reg=ridge*np.eye(a.shape[1]);reg[-1,-1]*=.01
        extra=beta*len(a)/max(1,len(q))*(q.T@q)
        w=np.linalg.solve(a.T@a+reg+extra,a.T@t);ret.append(w)
    return tuple(ret)
def predict(model,x):
    a=np.c_[np.asarray(x,float),np.ones(len(x))]
    return np.concatenate([a@w for w in model],axis=1)
