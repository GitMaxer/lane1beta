"""A88 learn C geometry from pairwise independently measured future sensor
similarity, not a specific response token. Early HAPT prefix from A86.
Same bounded 19 observed first-level/anchor coordinates across methods.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA,pairs,rawdist
from .benchmark_prefix_forecast_atlas import features

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def train_diag(dx,fy,dc,cy,dh,hy,full,seed):
    torch.manual_seed(seed);d=dx.shape[1];X,Y,C,H=[torch.tensor(x,dtype=torch.float64)for x in (dx,fy,dc,dh)]
    if full:P=torch.nn.Parameter(torch.eye(d,dtype=torch.float64)/np.sqrt(d))
    else:P=torch.nn.Parameter(torch.full((d,),-2.5,dtype=torch.float64))
    opt=torch.optim.Adam([P],lr=.025);best=None
    def k(z):
        return torch.exp(-((z@P).square().sum(1)if full else (z.square()*torch.nn.functional.softplus(P)).sum(1)))
    for ep in range(241):
        if ep in (0,20,60,120,240):
            with torch.no_grad():
                c=rmse(k(C).numpy(),cy)
                if best is None or c<best[0]:best=(c,ep,P.detach().clone())
        if ep==240:break
        opt.zero_grad();loss=(k(X)-Y).square().mean()+.0005*P.square().mean();loss.backward();opt.step()
    c,ep,p=best
    with torch.no_grad():P.copy_(p);h=k(H).numpy()
    return dict(cal=c,held=rmse(h,hy),selected_epoch=ep,parameter_bytes=P.numel()*8)
def train_harmonic(dx,fy,dc,cy,dh,hy,kind,seed):
    rng=np.random.default_rng(seed);d=dx.shape[1];n=32
    X,Y,C,H=[torch.tensor(x,dtype=torch.float64)for x in (dx,fy,dc,dh)]
    mixed=n-d if kind=='retentive'else n
    init=rng.normal(size=(d,mixed))/np.sqrt(d)
    W=torch.nn.Parameter(torch.tensor(init,dtype=torch.float64),requires_grad=kind!='fixed')
    L=torch.nn.Parameter(torch.zeros(n,dtype=torch.float64))
    if kind=='retentive':R=torch.nn.Parameter(torch.zeros(d,dtype=torch.float64))
    else:R=None
    params=[L]+([W]if W.requires_grad else [])+([R]if R is not None else [])
    opt=torch.optim.Adam(params,lr=.025);best=None
    def weights():
        # Positive floor preserves every plane; weights sum exactly 1
        # numerically. C has unit norm by construction.
        return .15/n+.85*torch.softmax(L,0)
    def phase(z):
        mixed=z@(3.*torch.tanh(W))
        if R is None:return mixed
        return torch.cat((z*(.15+1.35*torch.sigmoid(R)),mixed),1)
    def k(z):return (torch.cos(phase(z))*weights()).sum(1)
    for ep in range(241):
        if ep in (0,20,60,120,240):
            with torch.no_grad():
                c=rmse(k(C).numpy(),cy)
                if best is None or c<best[0]:best=(c,ep,[p.detach().clone()for p in params])
        if ep==240:break
        opt.zero_grad();loss=(k(X)-Y).square().mean()+.001*W.square().mean();loss.backward();opt.step()
    c,ep,state=best
    with torch.no_grad():
        for p,v in zip(params,state):p.copy_(v)
        h=k(H).numpy()
        # Verify geometric kernel is explicitly the Euclidean dot of C.
        z=torch.tensor(rng.uniform(-1,1,(20,d)),dtype=torch.float64);phi=phase(z)
        Cvec=torch.stack((torch.cos(phi),torch.sin(phi)),dim=-1)*torch.sqrt(weights())[None,:,None]
        Cvec=Cvec.reshape(len(z),64)
        direct=(Cvec[:-1]*Cvec[1:]).sum(1);law=k(z[:-1]-z[1:])
        assert torch.allclose(direct,law,atol=1e-12,rtol=1e-12)
        changed=z.clone();changed[:,0]+=.01
        if kind=='retentive':assert torch.equal(phase(z)[:,1:d],phase(changed)[:,1:d])
    return dict(cal=c,held=rmse(h,hy),selected_epoch=ep,parameter_bytes=sum(p.numel()*8 for p in params),
        norm_error=float(torch.max(abs(Cvec.norm(dim=1)-1))),protected_real_coordinates=2*(d-1)if kind=='retentive'else 0)
def run(seed,records,users):
    rng=np.random.default_rng(seed);F=[features(e,np.random.default_rng(seed+151))for u,a,e in records]
    # First-level 7 and anchor 12; same observed C coordinates every arm.
    raw=np.stack([np.r_[r['first'][:7],r['first'][28:40]]for r in F]);Y=np.stack([r['target']for r in F])
    user=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(user,z))for z in (p[:12],p[12:19],p[19:])]
    f,c,h=[pairs(z,user,rng,limit=1536)for z in (fit,cal,held)]
    mu=raw[fit].mean(0);sd=np.maximum(raw[fit].std(0),1e-8);X=np.tanh(.5*(raw-mu)/sd)
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])))
    def target(z):return np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale)
    fx,cx,hx=[X[z[0]]-X[z[1]]for z in (f,c,h)];fy,cy,hy=map(target,(f,c,h))
    # Fixed raw RBF same observed feature coordinates; scale CAL chosen.
    rates=[.125,.25,.5,1.,2.,4.,8.]
    opts=[(rmse(np.exp(-r*np.sum(cx*cx,1)),cy),r)for r in rates];cv,rate=min(opts)
    out=[dict(mode='flat_rbf',cal=cv,held=rmse(np.exp(-rate*np.sum(hx*hx,1)),hy),rate=rate)]
    for full in (False,True):out.append(dict(mode='full_psd'if full else 'diagonal_psd',**train_diag(fx,fy,cx,cy,hx,hy,full,seed)))
    for k in ('fixed','dense','retentive'):out.append(dict(mode=k,**train_harmonic(fx,fy,cx,cy,hx,hy,k,seed+7)))
    # Strong supervised output-specific comparator: ridge predicted
    # future vector then RBF, CAL selects fit penalty and kernel scale.
    A=X[fit];A=A-A.mean(0);B=Y[fit]-Y[fit].mean(0);opts=[]
    for l in (.01,.1,1.,10.,100.):
        w=np.linalg.solve(A.T@A+l*np.eye(A.shape[1]),A.T@B)
        for rate in rates:
            sim=lambda z:np.exp(-rate*np.sum((z@w)**2,1)/scale)
            opts.append((rmse(sim(cx),cy),l,rate,rmse(sim(hx),hy)))
    val,l,r,he=min(opts,key=lambda x:(x[0],x[1],x[2]));out.append(dict(mode='output_ridge_kernel',cal=val,held=he,lambda_=l,rate=r))
    return dict(seed=seed,n=len(records),pairs=[len(f[0]),len(c[0]),len(h[0])],rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110];out=[]
    for seed in (14001,14002,14003):
        out.append(run(seed,records,users));print(out[-1],flush=True)
        Path(__file__).with_name('A88_RESULTS.json').write_text(json.dumps(dict(scope='Fresh HAPT early measured prefix geometry learned from pairwise independent future measured sensor similarities; matched source coordinates, unit C64 explicit phase kernel, independent participant splits; future output comparator not C-only',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
