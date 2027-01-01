"""A91 nested C64→256→512 learned physical metrics; true extra observed
descriptor components vs redundant harmonics. Preserve band bytes, no
global renormalization. Explicit weighted band kernel, no native reader.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA,pairs,rawdist
from .benchmark_prefix_forecast_atlas import features
from .learned_phase_chart import LearnedPhaseChart,PhaseObservation

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def dots(C,p):return np.sum(C[p[0]]*C[p[1]],axis=1)
def train_band(raw,fit,f,c,h,fy,cy,hy,base_f,base_c,base_h,planes,seed):
    rng=np.random.default_rng(seed);mu=raw[fit].mean(0);sd=np.maximum(raw[fit].std(0),1e-8);X=np.tanh(.5*(raw-mu)/sd)
    d=X.shape[1];dx=X[f[0]]-X[f[1]];dc=X[c[0]]-X[c[1]]
    F,C,Y,B,BC=[torch.tensor(x,dtype=torch.float64)for x in (dx,dc,fy,base_f,base_c)]
    W=torch.nn.Parameter(torch.tensor(rng.normal(size=(d,planes))/np.sqrt(d),dtype=torch.float64))
    L=torch.nn.Parameter(torch.zeros(planes,dtype=torch.float64));A=torch.nn.Parameter(torch.tensor(-.8,dtype=torch.float64))
    opt=torch.optim.Adam([W,L,A],lr=.02);best=None
    def freq():return 2.*torch.tanh(W)
    def weight():return .15/planes+.85*torch.softmax(L,0)
    def alpha():return .9*torch.sigmoid(A) # previous metric at least 10%
    def k(z,b):return (1-alpha())*b+alpha()*(torch.cos(z@freq())*weight()).sum(1)
    for ep in range(161):
        if ep in (0,20,60,120,160):
            with torch.no_grad():
                cv=rmse(k(C,BC).numpy(),cy)
                if best is None or cv<best[0]:best=(cv,ep,W.detach().clone(),L.detach().clone(),A.detach().clone())
        if ep==160:break
        opt.zero_grad();loss=(k(F,B)-Y).square().mean()+.002*W.square().mean();loss.backward();opt.step()
    cv,ep,w,l,a=best
    with torch.no_grad():
        W.copy_(w);L.copy_(l);A.copy_(a)
        phi=X@freq().numpy();weight_=weight().numpy();coef=float(alpha())
    band=(np.stack((np.cos(phi),np.sin(phi)),axis=-1)*np.sqrt(weight_)[None,:,None]).reshape(len(X),2*planes).astype('<f4')
    assert np.max(abs(np.linalg.norm(band,axis=1)-1))<2e-6
    info=dict(cal=cv,epoch=ep,alpha=coef,numeric_model_bytes=4*(d*planes+planes+2*d))
    return band,coef,info
def noisy_band(C,rng,noise):
    q=C+rng.normal(size=C.shape)*noise/np.sqrt(C.shape[1]);return q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
def run(row,records,users):
    seed=row['seed'];rng=np.random.default_rng(seed);F=[features(e,np.random.default_rng(seed+151))for u,a,e in records]
    base=np.stack([np.r_[r['first'][:7],r['first'][28:40]]for r in F]);extra1=np.stack([r['dct'][:48]for r in F])
    extra2=np.stack([np.r_[r['signature'][7:28],r['moments'][:36]]for r in F]);Y=np.stack([r['target']for r in F]);u=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(u,z))for z in (p[:12],p[12:19],p[19:])]
    f,c,h=[pairs(z,u,rng,limit=1536)for z in (fit,cal,held)]
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])));target=lambda z:np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale);fy,cy,hy=map(target,(f,c,h))
    manifest=dict(archive=HAPT_SHA,seed=seed,fit=[records[i][2]['source']for i in fit],cal=[records[i][2]['source']for i in cal],fit_pairs=[f[0].tolist(),f[1].tolist()],cal_pairs=[c[0].tolist(),c[1].tolist()],feature='early_1s_first19_v1',target='future_scaled_70_80_95_105_pair_rbf')
    calpin=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    learned=next(x for x in row['rows']if x['mode']==row['selected']);chart=LearnedPhaseChart.from_model(HAPT_SHA,calpin,row['selected'],seed,learned['model'])
    C0=np.stack([chart.encode(PhaseObservation.from_values(e['source'],0,HAPT_SHA,base[i])).values for i,(u,a,e) in enumerate(records)])
    Kf,Kc,Kh=[dots(C0,z)for z in (f,c,h)];out=[]
    for mode,E1,E2 in [('redundant',base,base),('added_views',extra1,extra2)]:
        B1,a1,i1=train_band(E1,fit,f,c,h,fy,cy,hy,Kf,Kc,Kh,96,seed+720)
        kf,kc,kh=[(1-a1)*old+a1*dots(B1,z)for old,z in zip((Kf,Kc,Kh),(f,c,h))]
        B2,a2,i2=train_band(E2,fit,f,c,h,fy,cy,hy,kf,kc,kh,128,seed+721)
        C256=np.concatenate((C0,B1),axis=1);C512=np.concatenate((C256,B2),axis=1)
        assert C0.tobytes()==C256[:,:64].tobytes() and C256.tobytes()==C512[:,:256].tobytes()
        weights=[(1-a2)*(1-a1),(1-a2)*a1,a2]
        noisy=[]
        for n in (0.,.35,.7):
            bands=[noisy_band(x,np.random.default_rng(seed+800+i),n)for i,x in enumerate((C0,B1,B2))]
            noisy.append(dict(noise=n,width64=rmse(dots(bands[0],h),hy),
                width256=rmse((1-a1)*dots(bands[0],h)+a1*dots(bands[1],h),hy),
                width512=rmse(sum(w*dots(x,h)for w,x in zip(weights,bands)),hy)))
        result=dict(mode=mode,base_held=rmse(Kh,hy),held256=rmse(kh,hy),held512=rmse((1-a2)*kh+a2*dots(B2,h),hy),
            band1=i1,band2=i2,weights512=weights,prefix_count=len(C0),stress=noisy,whole_norm512=float(np.mean(np.linalg.norm(C512,axis=1))))
        out.append(result);print(seed,result,flush=True)
    return dict(seed=seed,base_chart_pin=chart.chart_pin,n=len(records),pairs=[len(f[0]),len(c[0]),len(h[0])],rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110];out=[]
    for row in json.loads(Path(__file__).with_name('A89_RESULTS.json').read_text())['rows']:
        out.append(run(row,records,users));Path(__file__).with_name('A91_RESULTS.json').write_text(json.dumps(dict(scope='Nested physical C64/256/512 from actual learned base; additional observed waveform/area/moment views vs redundant first-level harmonics; same numeric band budgets, CAL coefficient+checkpoint, no global renormalization or runtime claim',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
