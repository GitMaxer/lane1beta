"""Pure sign discrepancy minimization with exact within-source Gram preservation."""
import numpy as np

def design(a,b,fixed,seed,sweeps=4,bank=64):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);fixed=np.asarray(fixed,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or fixed.shape!=(a.shape[1],)or not np.all(abs(fixed)==1):raise ValueError('bounded same geometry')
    if min(len(a),len(b))<1 or a.shape[1]>8192 or len(a)*len(b)>1024:raise ValueError('bounded observed train geometry')
    a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
    c=(a[:,None,:]*b[None,:,:]).reshape(-1,a.shape[1])
    return design_matrix(c,fixed,seed,sweeps,bank)

def design_matrix(c,fixed,seed,sweeps=4,bank=64):
    c=np.asarray(c,dtype=np.float64);fixed=np.asarray(fixed,dtype=np.float64)
    if c.ndim!=2 or c.shape[1]!=len(fixed) or not np.isfinite(c).all() or not np.all(abs(fixed)==1) or not 1<=len(c)<=4096:raise ValueError('bounded weighted discrepancy matrix')
    rng=np.random.default_rng(seed);masks=rng.choice(np.array([-1.,1.]),(bank,len(fixed)));masks[0]=fixed
    score=np.sum((c@masks.T)**2,axis=0);m=masks[int(np.argmin(score))].copy()
    base=m.copy();r=c@m;loss=[float(r@r)];sq=np.sum(c*c,axis=0)
    for _ in range(sweeps):
        for i in rng.permutation(len(m)):
            col=c[:,i]*m[i]
            if float(r@col)>float(sq[i])+1e-15:
                r-=2*col;m[i]=-m[i]
        loss.append(float((c@m)@(c@m)))
    if any(v>u+1e-12 for u,v in zip(loss,loss[1:])):raise AssertionError('coordinate descent increased objective')
    return base,m,dict(fixed_loss=float((c@fixed)@(c@fixed)),bank_loss=loss[0],greedy_loss=loss[-1],history=loss)

def evaluate(a,b,m):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
    z=b*m;v=a@z.T
    _,s,vt=np.linalg.svd(a,full_matrices=False);q=vt[s>max(s[0]*1e-10,1e-12)]
    free=1-np.sum((z@q.T)**2,axis=1)
    gram=float(np.max(abs(z@z.T-b@b.T)))
    assert gram<1e-12
    return dict(pairs=v.size,mean_abs=float(np.mean(abs(v))),max_abs=float(np.max(abs(v))),mean_free=float(np.mean(free)),min_free=float(np.min(free)),within_gram_error=gram)
