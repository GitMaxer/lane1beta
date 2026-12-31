"""M340 local observed-equivalence contrast under the fixed rich mask.
Each pair consists of distinct lexically sourced paths whose common
endpoint was independently qualified in M. Only source-derived groups;
no target token or output feedback. Fit/CAL/HELD endpoint-disjoint.
Learn local between/within scatter directions with bounded rich-row norm.
"""
import numpy as np

def fit_rich_pair_contrast(W,mask,native_d,fit,cal,*,mode='contrast'):
    w=np.asarray(W,dtype=np.float64);m=np.asarray(mask);X=np.asarray(fit,dtype=np.float64);C=np.asarray(cal,dtype=np.float64)
    if w.ndim!=2 or m.shape!=(w.shape[1],) or not np.issubdtype(m.dtype,np.integer) or not 1<=native_d<w.shape[1] or X.ndim!=3 or C.ndim!=3 or X.shape[1:]!=(2,w.shape[1]-native_d) or C.shape[1:]!=X.shape[1:] or min(len(X),len(C))<2 or mode not in ('contrast','shuffled','unpaired') or not all(np.isfinite(v).all() for v in (w,X,C)) or np.any((m<0)|(m>=len(w))):raise ValueError('bounded observed-equivalence source geometry')
    if np.any(w[np.arange(len(w))[:,None]!=m[None,:]]!=0):raise ValueError('off-mask native weights')
    z=w.copy();info=[];rich=m[native_d:]
    def scatter(x):
        mean=x.mean(axis=1);q=mean-mean.mean(0);diff=(x[:,0]-x[:,1])*.5
        return q.T@q/len(q),diff.T@diff/len(diff)
    for i in range(len(w)):
        idx=np.flatnonzero(rich==i);old=w[i,native_d+idx];norm=np.linalg.norm(old)
        if len(idx)<2 or norm<1e-12:info.append(dict(branch=i,step=0.,cal_before=0.,cal_after=0.,changed=0));continue
        x=X[:,:,idx].copy();c=C[:,:,idx]
        if mode=='shuffled':x[:,1]=np.roll(x[:,1],1,axis=0)
        B,Wn=scatter(x);Q,R=scatter(c);ridge=max(1e-10,.25*float(np.trace(B+Wn))/len(idx));ridge_c=max(1e-10,.25*float(np.trace(Q+R))/len(idx))
        if mode=='unpaired':
            q=x.reshape(-1,len(idx));q-=q.mean(0);_,V=np.linalg.eigh(q.T@q);v=V[:,-1]
        else:
            e,V=np.linalg.eigh(Wn+ridge*np.eye(len(idx)));inv=(V*(1/np.sqrt(e)))@V.T;_,U=np.linalg.eigh(inv@B@inv);v=inv@U[:,-1]
        v=v*norm/max(np.linalg.norm(v),1e-12)
        if np.dot(v,old)<0:v=-v
        def score(t):return float((t@Q@t)/(t@R@t+ridge_c*(t@t)))
        opts=[(score(old),0.,old)]
        for step in (.125,.25,.5,1.):
            a=old*(1.-step)+v*step;a=a*norm/max(np.linalg.norm(a),1e-12);opts.append((score(a),step,a))
        value,step,best=max(opts,key=lambda x:(x[0],-x[1]));z[i,native_d+idx]=best;info.append(dict(branch=i,step=step,cal_before=score(old),cal_after=value,changed=int(np.count_nonzero(best!=old))))
    assert np.array_equal(z[:,:native_d],w[:,:native_d]);assert np.allclose(np.linalg.norm(z[:,native_d:],axis=1),np.linalg.norm(w[:,native_d:],axis=1),rtol=1e-12,atol=1e-12);return z,info
