"""A85 ordered degree-2 continuous path signature from measured HAPT.
Chen/BCH composition for 7 local axes; no full tensor/Clifford expansion.
Predict independent after accelerometer direction from before+motion only.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.fft import dct
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA

def signature(dx):
    dx=np.asarray(dx,float);s=dx.sum(0);p=np.cumsum(dx,axis=0)-dx
    A=(p.T@dx-dx.T@p)/2
    return s,A
def compose(x,y):
    a,A=x;b,B=y
    return a+b,A+B+(np.outer(a,b)-np.outer(b,a))/2
def flatten(x):
    a,A=x;return np.r_[a,A[np.triu_indices(len(a),1)]]
def features(e,rng):
    # Same actually observed before+motion, no after during encoding.
    scale=np.array([1.,1.,1.,2.,2.,2.])
    before=e['before']/scale;motion=e['motion']/scale
    def increments(x):return np.c_[np.full(len(x),.02),x*.02]
    a,b=signature(increments(before)),signature(increments(motion))
    z=compose(a,b);direct=signature(np.concatenate((increments(before),increments(motion))))
    assert np.allclose(flatten(z),flatten(direct),rtol=1e-10,atol=1e-10)
    swapped=compose(b,a);delta=float(np.linalg.norm(flatten(z)-flatten(swapped)))
    rev=signature(np.concatenate((increments(before),increments(motion)[::-1])))
    shuffled=signature(increments(np.concatenate((before,motion))[rng.permutation(len(before)+len(motion))]))
    # Include start mean and terminal measured motion mean identically
    # across signature controls; after is exclusively target.
    anchor=np.r_[before.mean(0),motion[-min(32,len(motion)):].mean(0)]
    def packed(sig):return np.r_[flatten(sig),anchor,np.zeros(64-28-12)]
    def resample(x):return np.stack([np.interp(np.linspace(0,1,32),np.linspace(0,1,len(x)),x[:,j])for j in range(6)],1)
    raw=np.r_[resample(before).ravel(),resample(motion).ravel()]
    f=np.r_[dct(resample(before),axis=0,norm='ortho')[:4].ravel(),dct(resample(motion),axis=0,norm='ortho')[:4].ravel(),anchor, len(motion)*.02,0,0,0]
    flat=np.r_[before.mean(0),before.std(0),motion.mean(0),motion.std(0),motion.max(0),motion.min(0),anchor,len(motion)*.02,np.zeros(15)]
    target=e['after'][:,:3].mean(0);target/=max(np.linalg.norm(target),1e-12)
    return dict(signature=packed(z),swapped=packed(swapped),reversed=packed(rev),shuffled=packed(shuffled),
        first_level=np.r_[z[0],np.zeros(21),anchor,np.zeros(24)],dct=f,moments=flat,raw=raw,target=target,order_delta=delta)
def ridge(F,Y,fit,cal,held):
    mu=F[fit].mean(0);sd=np.maximum(F[fit].std(0),1e-8);X=np.clip((F-mu)/sd,-20,20)
    m=Y[fit].mean(0);a=X[fit];b=Y[fit]-m
    out=[]
    for l in (.01,.1,1.,10.,100.):
        w=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@b)
        q=X@w+m;q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        out.append((float(np.mean(np.linalg.norm(q[cal]-Y[cal],axis=1))),l,q))
    c,l,q=min(out,key=lambda a:a[0])
    return dict(lambda_=l,cal=c,held=float(np.mean(np.linalg.norm(q[held]-Y[held],axis=1))))
def run(seed,records,users):
    rng=np.random.default_rng(seed);F=[features(e,rng)for u,a,e in records];Y=np.stack([r['target']for r in F]);u=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(u,z))for z in (p[:12],p[12:19],p[19:])]
    rows=[]
    for k in ('signature','first_level','swapped','reversed','shuffled','dct','moments'):
        X=np.stack([r[k]for r in F]);assert X.shape[1]==64
        rows.append(dict(mode=k,**ridge(X,Y,fit,cal,held)))
        # Same signature data, random Fourier 64 real coordinates.
        if k in ('signature','dct'):
            mu=X[fit].mean(0);sd=np.maximum(X[fit].std(0),1e-8);Z=np.clip((X-mu)/sd,-20,20);W=rng.normal(size=(64,32))/8
            options=[]
            for rate in (.25,.5,1.,2.):
                phi=rate*Z@W;C=np.stack((np.cos(phi),np.sin(phi)),axis=-1).reshape(len(Z),64)/np.sqrt(32)
                options.append(dict(rate=rate,**ridge(C,Y,fit,cal,held)))
            rows.append(dict(mode=k+'_fpe',**min(options,key=lambda a:a['cal'])))
    raw=np.stack([r['raw']for r in F]);mu=raw[fit].mean(0)
    _,_,V=np.linalg.svd(raw[fit]-mu,full_matrices=False)
    rows.append(dict(mode='pca64',**ridge((raw-mu)@V[:64].T,Y,fit,cal,held)))
    base=np.array([e['motion'][-min(32,len(e['motion'])):,:3].mean(0)for u,a,e in records]);base/=np.maximum(np.linalg.norm(base,axis=1,keepdims=True),1e-12)
    return dict(seed=seed,n=len(records),fit=len(fit),cal=len(cal),held=len(held),order_delta=float(np.mean([r['order_delta']for r in F])),terminal_sensor_baseline=float(np.mean(np.linalg.norm(base[held]-Y[held],axis=1))),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES];out=[]
    for seed in (13701,13702,13703):
        out.append(run(seed,records,users));print(out[-1],flush=True)
        Path(__file__).with_name('A85_RESULTS.json').write_text(json.dumps(dict(scope='Actual HAPT before/motion-only time-augmented integrated sensor path degree-2 logsignature, independent after gravity direction, participant-disjoint FIT/CAL/HELD, order controls, matched 64D receiver input',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',references=['https://arxiv.org/abs/1603.03788','https://arxiv.org/abs/2311.12214'],rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
