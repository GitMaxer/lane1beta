"""M321 detached local alpha adaptation from real physiological branch drives.
No class labels, token logits, target spikes, or teacher field. Maximize
observed rich-minus-zero conductance variance in each neuron's seven branch
coordinates while preserving its average zero-input operating drive. CAL
independent physical episodes choose global update strength under a baseline
transfer drift budget. Fixed nonnegative alpha remains in native bounds.
"""
import numpy as np

def transfer(x,alpha):
    z=np.sum(x*alpha[None,:,:],axis=-1);return 8*np.tanh(.18*z+.025*z*z)

def _check(alpha,b,r):
    a=np.asarray(alpha,dtype=np.float64);b=np.asarray(b,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=3 or b.shape!=r.shape or b.shape[1:]!=a.shape or len(b)<2 or not all(np.isfinite(v).all() for v in (a,b,r)) or np.min(a)<.1 or np.max(a)>2.5 or np.min(b)<0 or np.min(r)<0:raise ValueError('bounded local branch observations')
    return a,b,r

def fit_alpha(alpha,base,rich,cal_base,cal_rich,*,mode='principal',max_drift=.01):
    a,b,r=_check(alpha,base,rich);_,c,d=_check(alpha,cal_base,cal_rich)
    if mode not in ('principal','permuted','diverse') or not 0<=max_drift<=.02:raise ValueError('bounded contrast training policy')
    delta=r-b;mu=b.mean(0);options=[];vec=np.zeros_like(a);variance=[]
    for i in range(len(a)):
        x=delta[:,i,:]
        if mode=='permuted':x=x[:,np.roll(np.arange(a.shape[1]),1)]
        u=mu[i];norm=np.linalg.norm(u);P=np.eye(a.shape[1])-(np.outer(u,u)/(norm*norm) if norm>1e-12 else 0.);G=P@(x.T@x/len(x))@P;e,V=np.linalg.eigh(G);order=np.argsort(e)[::-1];ind=order[(i%min(3,len(order))) if mode=='diverse' else 0];v=P@V[:,ind];v/=max(np.linalg.norm(v),1e-12)
        # Sign inferred from local variance with existing alpha, not any
        # semantic class. Both signs can be valid; deterministic tie.
        if float(v@G@a[i])<0:v=-v
        vec[i]=v;variance.append(float(e[ind]))
    ref0=transfer(c,a);ref1=transfer(d,a);baseline=float(np.mean((ref1-ref0)**2));limit=max_drift*max(baseline,1e-10)
    for step in (0.,.0625,.125,.25,.5):
        z=np.clip(a+step*vec,.1,2.5);drift=float(np.mean((transfer(c,z)-ref0)**2));signal=float(np.mean((transfer(d,z)-transfer(c,z))**2));options.append((step,drift,signal,z))
    valid=[v for v in options if v[1]<=limit+1e-15];best=min(valid,key=lambda v:(-v[2],v[1],v[0]));step,drift,signal,z=best
    return z,dict(mode=mode,step=step,cal_signal=signal,cal_baseline_signal=baseline,cal_baseline_drift=drift,cal_drift_limit=limit,mean_local_variance=float(np.mean(variance)),changed=int(np.count_nonzero(z!=a)),candidate_grid=[(v[0],v[1],v[2]) for v in options])
