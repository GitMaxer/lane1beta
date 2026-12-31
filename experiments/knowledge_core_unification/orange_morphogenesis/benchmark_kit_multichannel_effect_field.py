"""M220: source-acquired multi-output physical prediction field from real
motion stream. Past .5-second joint and root velocity state predicts future
.75-second signed displacements. Only FIT observed later frames write M;
HELD prior encodes a query without any later observation or class label.
Evaluate raw linear and 64/256/512 nonlinear HDC feature geometries versus
damped persistence, zero, and cross-actor source misassociation.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_online_angular_memory import wrap

def vector(r,ix,horizon=.75):
    dt=np.diff(r['time'][ix]);a=r['angles'][ix];rot=r['rotation'][ix,2]
    joint=wrap(np.diff(a,axis=0)).sum(0)/dt.sum()*horizon
    yaw=wrap(np.diff(rot)).sum()/dt.sum()*horizon
    xy=np.diff(r['position'][ix,:2],axis=0)/1000.;theta=rot[:-1]+wrap(np.diff(rot))*.5
    x=np.sum(xy[:,0]*np.cos(theta)+xy[:,1]*np.sin(theta))/dt.sum()*horizon
    y=np.sum(-xy[:,0]*np.sin(theta)+xy[:,1]*np.cos(theta))/dt.sum()*horizon
    return np.r_[joint,x,y,yaw]

def records(rs):
    A=[];Y=[];B=[];G=[];C=[]
    for r in rs:
        t=r['time']-r['time'][0];a=r['angles']
        for end in np.arange(.5,t[-1]-.75+1e-10,.75):
            pre=np.flatnonzero((t>=end-.5)&(t<end));post=np.flatnonzero((t>=end)&(t<end+.75))
            if len(pre)<8 or len(post)<8:continue
            seg=np.array_split(pre,2);cue=[];past=[]
            for q in seg:
                z=vector(r,q);p=a[q]
                cue.extend(np.r_[np.sin(p).mean(0),np.cos(p).mean(0),np.tanh(z),np.tanh(abs(z))]);past.append(z)
            A.append(cue);Y.append(vector(r,post));B.append(np.stack(past));G.append(r['group']);C.append(r['id'])
    return np.asarray(A),np.asarray(Y),np.asarray(B),np.asarray(G),np.asarray(C)

def panel(seed,X,Y,B,G,C):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def weights(ix):
        _,rev,count=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/count[rev]
    w=weights(fi);w=np.sqrt(w/w.mean())
    scale=np.maximum(np.sqrt(np.average(Y[fi]**2,axis=0,weights=w*w)),.05);Y=Y/scale;B=B/scale
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=weights(ix)))
    b_i=min(range(2),key=lambda j:loss(B[ca,j],ca));base=B[:,b_i]
    # Per-axis learned damping from independent CAL; no suffix at inference.
    beta=np.clip(np.sum(weights(ca)[:,None]*base[ca]*Y[ca],axis=0) / np.maximum(np.sum(weights(ca)[:,None]*base[ca]**2,axis=0),1e-12),0,1.5)
    damp=base*beta
    mu=np.average(X[fi],axis=0,weights=w*w);sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w*w)),.05);A=(X-mu)/sd
    order=np.argsort(G[fi],kind='stable');shift=int(max(np.unique(G[fi],return_counts=True)[1]));assert shift*2<=len(fi)
    sh=np.empty(len(fi),dtype=int);sh[order]=fi[np.roll(order,shift)];assert np.all(G[sh]!=G[fi])
    def metrics(p,ix):
        t=Y[ix];a=np.linalg.norm(p,axis=1);b=np.linalg.norm(t,axis=1);cos=np.sum(p*t,axis=1)/np.maximum(a*b,1e-12)
        sign=np.sign(p[:,-1]);truth=np.sign(t[:,-1]);active=abs(t[:,-1])*scale[-1]>=.2;admit=abs(p[:,-1])*scale[-1]>=.2
        return dict(n=len(ix),mse=loss(p,ix),cosine=float(np.average(cos,weights=weights(ix))),yaw_mse=float(np.average(((p[:,-1]-t[:,-1])*scale[-1])**2,weights=weights(ix))),yaw_active=int(active.sum()),yaw_correct=int((active&admit&(sign==truth)).sum()),yaw_wrong=int((admit&(~active|(sign!=truth))).sum()))
    result={}
    for mode,F in [('raw_joint',A)]+[(f'hdc{d}',np.tanh(A@rng.choice((-1.,1.),size=(X.shape[1],d))/np.sqrt(X.shape[1]))) for d in (64,256,512)]:
        Z=np.column_stack((np.ones(len(F)),F));Aw=Z[fi]*w[:,None];opts=[]
        for l in (.1,1.,10.,100.,1000.):
            inv=np.linalg.solve(Aw.T@Aw+l*np.eye(Aw.shape[1]),Aw.T)
            # M is multichannel physical response; fit only observed source
            # residuals, not supplied category labels or future hidden inputs.
            for gain in (0.,.5,1.):
                r=Y-gain*damp;W=inv@(r[fi]*w[:,None]);S=inv@(r[sh]*w[:,None])
                pc=gain*damp[ca]+Z[ca]@W;ph=gain*damp[he]+Z[he]@W;ps=gain*damp[he]+Z[he]@S
                opts.append((loss(pc,ca),l,gain,ph,ps))
        cost,l,gain,ph,ps=min(opts,key=lambda x:(x[0],x[1],x[2]))
        result[mode]=dict(cal_mse=cost,lambda_=l,persistence_gain=gain,held=metrics(ph,he),mispaired=metrics(ps,he))
    chosen=min(result,key=lambda m:result[m]['cal_mse'])
    return dict(seed=seed,groups=[len(s) for s in sets],selected=chosen,held_zero=metrics(np.zeros_like(Y[he]),he),held_damped=metrics(damp[he],he),arms=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=panel(seed,X,Y,B,G,C);panels.append(r);print(seed,r['selected'],r['held_damped']['mse'],r['arms'][r['selected']]['held'],flush=True)
    a.out.write_text(json.dumps(dict(scope='47 observed continuous physical coordinates (44 joints,2 body-local root translations,1 yaw), actual past .5s and later .75s, group-separated FIT/CAL/HELD; richer M predicts future numeric field only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),shape=list(Y.shape),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
