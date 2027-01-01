"""A86: actual fixed early-prefix sensor forecast, no future duration input.
Bounded logsignature vs order-preserving first-level/flat controls.
Measured accelerometer/gyro target, not ground-truth orientation.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.fft import dct
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .benchmark_ordered_signature_atlas import signature,compose,flatten

SCALE=np.array([1.,1.,1.,2.,2.,2.])
def features(e,rng):
    before=e['before']/SCALE;motion=e['motion'][:50]/SCALE
    assert len(motion)==50 and len(e['motion'])>=110
    def inc(x):return np.c_[np.full(len(x),.02),x*.02]
    a=signature(inc(before));b=signature(inc(motion));z=compose(a,b)
    # Keep first/last 10 samples and all sample values, alter order only
    # inside the observed prefix. Terminal anchors exactly unchanged.
    reverse=motion.copy();reverse[10:40]=reverse[10:40][::-1]
    shuffle=motion.copy();shuffle[10:40]=shuffle[10:40][rng.permutation(30)]
    rz=compose(a,signature(inc(reverse)));sz=compose(a,signature(inc(shuffle)))
    assert np.allclose(z[0],rz[0],atol=1e-12)and np.allclose(z[0],sz[0],atol=1e-12)
    anchor=np.r_[before.mean(0),motion[-10:].mean(0)]
    def packed(sig):return np.r_[flatten(sig),anchor,np.zeros(24)]
    def resample(x):return np.stack([np.interp(np.linspace(0,1,32),np.linspace(0,1,len(x)),x[:,j])for j in range(6)],1)
    def dct_data(m):return np.r_[dct(resample(before),axis=0,norm='ortho')[:4].ravel(),dct(resample(m),axis=0,norm='ortho')[:4].ravel(),anchor,np.zeros(4)]
    raw=np.r_[resample(before).ravel(),resample(motion).ravel()]
    # Targets are measured future samples, not used to select length or
    # alignment except fixed availability criterion; windows [70:80],
    # [95:105] after motion onset. No target normalization to direction.
    future=np.r_[e['motion'][70:80].mean(0)/SCALE,e['motion'][95:105].mean(0)/SCALE]
    terminal=np.tile(motion[-10:].mean(0),2)
    slope=(motion[-10:].mean(0)-motion[-20:-10].mean(0))/.2
    extrap=np.r_[terminal[:6]+.5*slope,terminal[:6]+1.*slope]
    moments=np.r_[before.mean(0),before.std(0),motion.mean(0),motion.std(0),motion.max(0),motion.min(0),anchor,np.zeros(16)]
    return dict(signature=packed(z),reverse=packed(rz),shuffle=packed(sz),first=np.r_[z[0],np.zeros(21),anchor,np.zeros(24)],
        dct=dct_data(motion),dct_reverse=dct_data(reverse),dct_shuffle=dct_data(shuffle),moments=moments,raw=raw,target=future,
        terminal=terminal,extrap=extrap,delta_reverse=float(np.linalg.norm(flatten(z)-flatten(rz))),delta_shuffle=float(np.linalg.norm(flatten(z)-flatten(sz))))
def metric(pred,target):
    d=(pred-target).reshape(-1,2,6)
    return dict(mse=float(np.mean(d*d)),acc_rmse=float(np.sqrt(np.mean(d[:,:,:3]**2))),gyro_rmse=float(np.sqrt(np.mean(d[:,:,3:]**2))),
                near_rmse=float(np.sqrt(np.mean(d[:,0]**2))),far_rmse=float(np.sqrt(np.mean(d[:,1]**2))))
def fit_model(F,Y,base,fit,cal,held,contrasts=()):
    mu=F[fit].mean(0);sd=np.maximum(F[fit].std(0),1e-8)
    def norm(x):return np.clip((x-mu)/sd,-20,20)
    a=norm(F)[fit];b=(Y-base)[fit];m=b.mean(0);b=b-m
    options=[]
    for l in (.01,.1,1.,10.,100.,1e4):
        w=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@b)
        q=norm(F)@w+m+base
        options.append((metric(q[cal],Y[cal])['mse'],l,w,q))
    c,l,w,q=min(options,key=lambda a:a[0])
    return dict(lambda_=l,cal_mse=c,held=metric(q[held],Y[held]),contrasts={name:metric((norm(z)@w+m+base)[held],Y[held])for name,z in contrasts})
def run(seed,records,users):
    rng=np.random.default_rng(seed);F=[features(e,rng)for u,a,e in records];Y=np.stack([r['target']for r in F]);base=np.stack([r['terminal']for r in F])
    u=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(u,z))for z in (p[:12],p[12:19],p[19:])]
    rows=[]
    def f(k):return np.stack([r[k]for r in F])
    for name in ('signature','reverse','shuffle','first','dct','moments'):
        X=f(name);assert X.shape[1]==64
        contrast=[(k,f(k))for k in ('reverse','shuffle')]if name=='signature' else ([(k,f(k))for k in ('dct_reverse','dct_shuffle')]if name=='dct'else [])
        rows.append(dict(mode=name,**fit_model(X,Y,base,fit,cal,held,contrast)))
    raw=f('raw');mu=raw[fit].mean(0);_,_,V=np.linalg.svd(raw[fit]-mu,full_matrices=False)
    rows.append(dict(mode='pca64',**fit_model((raw-mu)@V[:64].T,Y,base,fit,cal,held)))
    # FPE mapping of identical 64D logsignature; fit-only normalization,
    # CAL bandwidth and ridge, same readout residual target.
    X=f('signature');mu=X[fit].mean(0);sd=np.maximum(X[fit].std(0),1e-8);W=rng.normal(size=(64,32))/8
    opts=[]
    for rate in (.125,.25,.5,1.):
        def enc(x):
            phi=rate*np.clip((x-mu)/sd,-20,20)@W
            return np.stack((np.cos(phi),np.sin(phi)),axis=-1).reshape(len(x),64)/np.sqrt(32)
        row=fit_model(enc(X),Y,base,fit,cal,held,[(k,enc(f(k)))for k in ('reverse','shuffle')]);opts.append(dict(rate=rate,**row))
    rows.append(dict(mode='signature_fpe',**min(opts,key=lambda x:x['cal_mse'])))
    return dict(seed=seed,n=len(records),fit=len(fit),cal=len(cal),held=len(held),terminal=metric(base[held],Y[held]),extrap=metric(f('extrap')[held],Y[held]),
                delta_reverse=float(np.mean([r['delta_reverse']for r in F])),delta_shuffle=float(np.mean([r['delta_shuffle']for r in F])),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110];out=[]
    for seed in (13801,13802,13803):
        out.append(run(seed,records,users));print(out[-1],flush=True)
        Path(__file__).with_name('A86_RESULTS.json').write_text(json.dumps(dict(scope='Actual HAPT fixed 1s motion prefix and before, withheld measured future acceleration/gyro windows, participant-disjoint, same 64D ridge residual inputs, matched order-only diagnostic preserving terminal samples',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
