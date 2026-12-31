"""M328 bounded local rich-afferent geometry from verified source fields.
Per native branch, only existing rich-mask coordinates participate. Learn
local covariance principal axes, no semantic classes, token targets or
output feedback. Preserve the exact stock64 and each rich row L2 norm.
Independent CAL fields choose local interpolation; coordinate-permutation
control has equal norm and dimensional budget. Detached research.
"""
import numpy as np

def fit_rich_covariance(W,mask,native_d,fit,cal,*,mode='principal'):
    w=np.asarray(W,dtype=np.float64);m=np.asarray(mask);X=np.asarray(fit,dtype=np.float64);C=np.asarray(cal,dtype=np.float64)
    if w.ndim!=2 or m.shape!=(w.shape[1],) or not np.issubdtype(m.dtype,np.integer) or not 1<=native_d<w.shape[1] or X.ndim!=2 or C.ndim!=2 or X.shape[1]!=w.shape[1]-native_d or C.shape[1]!=X.shape[1] or min(len(X),len(C))<2 or mode not in ('principal','permuted','diverse') or not all(np.isfinite(v).all() for v in (w,X,C)) or np.any((m<0)|(m>=len(w))):raise ValueError('bounded rich source geometry')
    if np.any(w[np.arange(len(w))[:,None]!=m[None,:]]!=0):raise ValueError('off-mask native weights')
    z=w.copy();info=[];rich=m[native_d:]
    for i in range(len(w)):
        idx=np.flatnonzero(rich==i);old=w[i,native_d+idx];norm=np.linalg.norm(old)
        if len(idx)<2 or norm<1e-12:info.append(dict(branch=i,step=0.,cal_before=0.,cal_after=0.,changed=0));continue
        x=X[:,idx];c=C[:,idx]
        if mode=='permuted':x=x[:,np.roll(np.arange(len(idx)),max(1,len(idx)//3))]
        q=x-x.mean(0);G=q.T@q/len(q);e,V=np.linalg.eigh(G);order=np.argsort(e)[::-1];v=V[:,order[(i%min(3,len(order))) if mode=='diverse' else 0]];v=v*norm
        if np.dot(v,old)<0:v=-v
        def score(t):return float(np.var(c@t))
        opts=[]
        for step in (0.,.125,.25,.5,1.):
            v1=old*(1.-step)+v*step;v1=v1*norm/max(np.linalg.norm(v1),1e-12);opts.append((score(v1),step,v1))
        value,step,best=max(opts,key=lambda x:(x[0],-x[1]));z[i,native_d+idx]=best;info.append(dict(branch=i,step=step,cal_before=score(old),cal_after=value,changed=int(np.count_nonzero(best!=old))))
    assert np.array_equal(z[:,:native_d],w[:,:native_d]);assert np.allclose(np.linalg.norm(z[:,native_d:],axis=1),np.linalg.norm(w[:,native_d:],axis=1),rtol=1e-12,atol=1e-12);return z,info
