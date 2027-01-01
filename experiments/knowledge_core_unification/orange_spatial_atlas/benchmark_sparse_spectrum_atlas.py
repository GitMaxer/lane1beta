"""A89 learn causal-source metric with explicitly localized physical factors.
No receiver-specific output; compare sparse and dense phase support. Save
actual FP32 calibrated spectrum/normalization and validate roundtrip.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA,pairs,rawdist
from .benchmark_prefix_forecast_atlas import features

D=19;PLANES=32
ACC=(1,2,3,7,8,9,13,14,15);GYRO=(4,5,6,10,11,12,16,17,18);ALL=tuple(range(D))
def support(mode,rng):
    if mode=='dense':return [ALL]*32,0
    anchors=list(range(D))if mode!='balanced7'else list(range(7))
    rows=[(i,)for i in anchors];pure=len(rows)
    if mode=='anchor_dense':rows += [ALL]*(32-pure)
    elif mode=='local19':rows += [ACC]*6+[GYRO]*6+[ALL]
    elif mode in ('balanced19','random19'):
        a,b=ACC,GYRO
        if mode=='random19':
            p=rng.permutation(np.r_[ACC,GYRO]);a=tuple(map(int,p[:9]));b=tuple(map(int,p[9:]))
        rows += [a]*4+[b]*4+[ALL]*5
    elif mode=='balanced7':rows += [ACC]*8+[GYRO]*8+[ALL]*9
    elif mode=='temporal19':rows += [tuple(range(0,7))]*3+[tuple(range(7,13))]*3+[tuple(range(13,19))]*3+[ALL]*4
    else:raise ValueError('mode')
    assert len(rows)==32;return rows,pure
def fit_mode(mode,seed,dx,fy,dc,cy,dh,hy,mu,sd):
    rng=np.random.default_rng(seed);rows,pure=support(mode,rng)
    mask=np.zeros((D,PLANES),bool)
    for k,r in enumerate(rows):mask[list(r),k]=True
    M=torch.tensor(mask,dtype=torch.float64)
    init=rng.normal(size=mask.shape)/np.sqrt(D)
    W=torch.nn.Parameter(torch.tensor(init,dtype=torch.float64))
    L=torch.nn.Parameter(torch.zeros(PLANES,dtype=torch.float64))
    X,Y,C,H=[torch.tensor(x,dtype=torch.float64)for x in (dx,fy,dc,dh)]
    opt=torch.optim.Adam([W,L],lr=.025);best=None
    def freq():
        f=3*torch.tanh(W)*M
        if pure:
            # Pure planes stay positive and strictly within one period on
            # bounded source coordinates. No mixed leakage into them.
            p=(.15+1.35*torch.sigmoid(W[:,:pure]))*M[:,:pure]
            f=torch.cat((p,f[:,pure:]),1)
        return f
    def weights():return .15/PLANES+.85*torch.softmax(L,0)
    def kernel(z):return (torch.cos(z@freq())*weights()).sum(1)
    def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
    for ep in range(241):
        if ep in (0,20,60,120,240):
            with torch.no_grad():
                c=rmse(kernel(C).numpy(),cy)
                if best is None or c<best[0]:best=(c,ep,W.detach().clone(),L.detach().clone())
        if ep==240:break
        opt.zero_grad();loss=(kernel(X)-Y).square().mean()+.001*(W*M).square().mean();loss.backward();opt.step()
    c,ep,w,l=best
    with torch.no_grad():
        W.copy_(w);L.copy_(l);h=kernel(H).numpy();F=freq().numpy();q=weights().numpy()
    # Persist exact learned sparse frequencies and weights in canonical
    # FP32 representation, not an abstract hyperparameter-only result.
    fs=F.astype('<f4');ws=q.astype('<f4')
    received=np.zeros_like(fs)
    for k,r in enumerate(rows):received[list(r),k]=fs[list(r),k]
    assert received.tobytes()==np.where(mask,fs,0.).astype('<f4').tobytes() or np.array_equal(received,fs)
    # Store sparse frequency values only. Float32 decoded kernel/point.
    hr=np.cos(dh.astype(np.float32)@received)@ws
    z=rng.uniform(-1,1,(20,D)).astype(np.float32)
    def encode(v):
        phase=v@received
        return (np.stack((np.cos(phase),np.sin(phase)),axis=-1)*np.sqrt(ws)[None,:,None]).reshape(len(v),64)
    base=encode(z);protected=[]
    for group in (ACC,GYRO):
        v=z.copy();v[:,group]=rng.uniform(-1,1,(len(v),len(group)))
        C2=encode(v);keep=np.array([not(set(group)&set(r))for r in rows]).repeat(2)
        assert base[:,keep].tobytes()==C2[:,keep].tobytes();protected.append(int(keep.sum()))
    model=dict(support=rows,frequency_values=[fs[list(r),k].tolist()for k,r in enumerate(rows)],weights=ws.tolist(),mu=np.asarray(mu,dtype='<f4').tolist(),sd=np.asarray(sd,dtype='<f4').tolist())
    return dict(mode=mode,cal=c,held=rmse(h,hy),selected_epoch=ep,wire_kernel_max_error=float(np.max(abs(hr-h))),wire_held=rmse(hr,hy),
        active_frequency_values=int(mask.sum()),numeric_model_bytes=4*(int(mask.sum())+PLANES+2*D),protected_acc_gyro=protected,
        norm_error=float(np.max(abs(np.linalg.norm(base,axis=1)-1))),model=model)
def run(seed,records,users):
    rng=np.random.default_rng(seed);F=[features(e,np.random.default_rng(seed+151))for u,a,e in records]
    raw=np.stack([np.r_[r['first'][:7],r['first'][28:40]]for r in F]);Y=np.stack([r['target']for r in F]);u=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(u,z))for z in (p[:12],p[12:19],p[19:])]
    f,c,h=[pairs(z,u,rng,limit=1536)for z in (fit,cal,held)]
    mu=raw[fit].mean(0);sd=np.maximum(raw[fit].std(0),1e-8);X=np.tanh(.5*(raw-mu)/sd)
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])));target=lambda z:np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale)
    fx,cx,hx=[X[z[0]]-X[z[1]]for z in (f,c,h)];fy,cy,hy=map(target,(f,c,h))
    out=[fit_mode(m,seed+7,fx,fy,cx,cy,hx,hy,mu,sd)for m in ('dense','anchor_dense','local19','balanced19','balanced7','random19','temporal19')]
    # Select one constrained policy using only CAL and requiring at least
    # 18 preserved real coordinates for each physical modality revision.
    local=[r for r in out if min(r['protected_acc_gyro'])>=18]
    chosen=min(local,key=lambda r:r['cal'])['mode']
    print(seed,chosen,[(r['mode'],r['held'],r['protected_acc_gyro'],r['numeric_model_bytes'])for r in out],flush=True)
    return dict(seed=seed,n=len(records),pairs=[len(f[0]),len(c[0]),len(h[0])],selected=chosen,rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110];out=[]
    for seed in (14101,14102,14103):
        out.append(run(seed,records,users));Path(__file__).with_name('A89_RESULTS.json').write_text(json.dumps(dict(scope='Fresh HAPT learned physical pairwise similarity, sparse local supports and actual FP32 learned spectrum with CAL selection under modality isolation constraint; unit C64, no native claim',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',rows=out,complete=len(out)==3),separators=(',',':'),sort_keys=True)+'\n')
