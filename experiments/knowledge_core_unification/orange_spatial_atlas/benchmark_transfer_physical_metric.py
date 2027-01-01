"""A92 fresh participant-disjoint WISDM metric transfer phone↔watch.
Learn C64 from actual independent endpoint proxy similarities; compare
known chronological gyro transport and learned flat/PSD controls.
Within-device pairs, no synchronized cross-device-pair assumption.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_wisdm_gravity_transport import load,apply,PIN
from .benchmark_hapt_atlas import pairs,rawdist

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def descriptor(row):
    u,dev,act,xm,ym,d,dt=row;x=xm[0];y=ym[0]
    split=np.array_split(d,3);rate=d/dt[:,None];speed=np.linalg.norm(rate,axis=1)
    # 19 source-observed values, end accelerometer absent. Device axes
    # are not aligned to a common external reference frame.
    f=np.r_[x,d.sum(0),np.concatenate([a.sum(0)for a in split]),dt.sum(),np.linalg.norm(d,axis=1).sum(),speed.mean(),speed.std()]
    p=apply(d,x,-1,True)
    return f,y,p
def fit_metric(kind,dx,fy,dc,cy,tests,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);d=dx.shape[1];n=32
    X,Y,C=[torch.tensor(x,dtype=torch.float64)for x in (dx,fy,dc)]
    if kind=='psd':
        W=torch.nn.Parameter(torch.eye(d,dtype=torch.float64)/np.sqrt(d));params=[W]
        def k(z):return torch.exp(-(z@W).square().sum(1))
    else:
        pure=d if kind=='retentive'else 0;mix=n-pure
        W=torch.nn.Parameter(torch.tensor(rng.normal(size=(d,mix))/np.sqrt(d),dtype=torch.float64))
        L=torch.nn.Parameter(torch.zeros(n,dtype=torch.float64));R=torch.nn.Parameter(torch.zeros(d,dtype=torch.float64))if pure else None
        params=[W,L]+([R]if pure else [])
        def k(z):
            v=z@(3*torch.tanh(W))
            if pure:v=torch.cat((z*(.15+1.35*torch.sigmoid(R)),v),1)
            w=.15/n+.85*torch.softmax(L,0)
            return (torch.cos(v)*w).sum(1)
    opt=torch.optim.Adam(params,lr=.025);best=None
    for ep in range(241):
        if ep in (0,20,60,120,240):
            with torch.no_grad():
                cv=rmse(k(C).numpy(),cy)
                if best is None or cv<best[0]:best=(cv,ep,[p.detach().clone()for p in params])
        if ep==240:break
        opt.zero_grad();loss=(k(X)-Y).square().mean()+.001*W.square().mean();loss.backward();opt.step()
    cv,ep,state=best
    with torch.no_grad():
        for p,v in zip(params,state):p.copy_(v)
        score={name:rmse(k(torch.tensor(a,dtype=torch.float64)).numpy(),b)for name,(a,b)in tests.items()}
    return dict(cal=cv,epoch=ep,held=score,trainable_bytes=sum(p.numel()*8 for p in params))
def run(seed,rec):
    raw,Y,physics=map(np.stack,zip(*(descriptor(r)for r in rec)));u=np.array([r[0]for r in rec]);dev=np.array([r[1]for r in rec])
    rng=np.random.default_rng(seed);users=np.array(sorted(set(u)));p=rng.permutation(users)
    fitu,calu,heldu=p[:25],p[25:37],p[37:];out=[]
    for src,dst in (('phone','watch'),('watch','phone')):
        fit=np.flatnonzero(np.isin(u,fitu)&(dev==src));cal=np.flatnonzero(np.isin(u,calu)&(dev==src))
        h1=np.flatnonzero(np.isin(u,heldu)&(dev==src));h2=np.flatnonzero(np.isin(u,heldu)&(dev==dst))
        f,c,h,g=[pairs(z,u,rng,limit=1536)for z in (fit,cal,h1,h2)]
        mu=raw[fit].mean(0);sd=np.maximum(raw[fit].std(0),1e-8);X=np.tanh(.5*(raw-mu)/sd)
        scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])));target=lambda z:np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale)
        dx,dc,dh,dg=[X[z[0]]-X[z[1]]for z in (f,c,h,g)];fy,cy,hy,gy=map(target,(f,c,h,g))
        tests={'in_device':(dh,hy),'cross_device':(dg,gy)}
        outrow=dict(seed=seed,fit_device=src,held_other=dst,windows=[len(fit),len(cal),len(h1),len(h2)],pairs=[len(f[0]),len(c[0]),len(h[0]),len(g[0])],methods=[])
        opts=[(rmse(np.exp(-r*np.sum(dc*dc,1)),cy),r)for r in (.125,.25,.5,1.,2.,4.,8.)]
        cv,rate=min(opts);outrow['methods'].append(dict(mode='flat_rbf',cal=cv,rate=rate,held={k:rmse(np.exp(-rate*np.sum(a*a,1)),b)for k,(a,b)in tests.items()}))
        point_kernel=lambda z:np.exp(-rawdist(physics[z[0]],physics[z[1]])/scale)
        outrow['methods'].append(dict(mode='physical_rotor',cal=rmse(point_kernel(c),cy),held={'in_device':rmse(point_kernel(h),hy),'cross_device':rmse(point_kernel(g),gy)}))
        for mode in ('psd','dense','retentive'):outrow['methods'].append(dict(mode=mode,**fit_metric(mode,dx,fy,dc,cy,tests,seed+21)))
        out.append(outrow);print(outrow,flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rec,miss=load(a.root);out=[]
    for seed in (14201,14202,14203):
        out.extend(run(seed,rec));Path(__file__).with_name('A92_RESULTS.json').write_text(json.dumps(dict(scope='Fresh WISDM participant-disjoint phone↔watch transfer; actual within-device measured endpoint proxy similarity; source start+gyro, inverse physics baseline, same observed 19 features for learned metrics, no synchronized cross-device equivalence or native claim',archive=PIN,source='https://doi.org/10.24432/C5HK59',records=len(rec),unqualified=miss,rows=out,complete=len(out)==6),indent=2,sort_keys=True)+'\n')
