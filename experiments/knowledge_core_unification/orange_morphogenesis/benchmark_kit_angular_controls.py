"""M218: independent actor-group calibration of proper angular prediction
controls: damped observed velocity, linear raw joints, and nonlinear HDC
feature residuals. Same measured observations, no held suffix features.
A small regularized model is allowed to win instead of richer geometry.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_online_angular_memory import windows

def panel(seed,X,Y,B,G,C):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def group_weights(ix):
        _,rev,count=np.unique(G[ix],return_inverse=True,return_counts=True)
        return 1/count[rev]
    w=group_weights(fi);w=np.sqrt(w/w.mean())
    def loss(p,ix):return float(np.average((p-Y[ix])**2,weights=group_weights(ix)))
    def score(p,ix,cut=.2):
        t=Y[ix];active=abs(t)>=.2;admit=abs(p)>=cut;correct=admit&active&(np.sign(p)==np.sign(t))
        return dict(n=len(ix),mse=loss(p,ix),correct=int(correct.sum()),wrong=int((admit&~correct).sum()),active=int(active.sum()),admissions=int(admit.sum()),neutral_false=int((admit&~active).sum()))
    # Actual source groups weigh equally even when they have more windows.
    b_i=min(range(2),key=lambda j:loss(B[ca,j],ca));base=B[:,b_i]
    mu=np.average(X[fi],axis=0,weights=w*w);sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w*w)),.05);A=(X-mu)/sd
    mean=float(np.average(Y[fi],weights=w*w))
    order=np.argsort(G[fi],kind='stable');counts=np.unique(G[fi],return_counts=True)[1];shift=int(max(counts))
    if shift*2>len(fi):raise ValueError('dominant source actor cannot be deranged')
    shuffled=np.empty(len(fi),dtype=int);shuffled[order]=fi[np.roll(order,shift)]
    assert len(set(shuffled))==len(fi) and np.all(G[shuffled]!=G[fi])
    candidates={'zero':(np.zeros(len(ca)),np.zeros(len(he)),{},np.zeros(len(he))),
                'mean':(np.full(len(ca),mean),np.full(len(he),mean),{},np.full(len(he),mean)),
                'persistence':(base[ca],base[he],dict(index=b_i),base[he])}
    # Damping is an important baseline: mean future velocity can shrink
    # without any high-dimensional knowledge being learned.
    def record(name,pc,ph,pars,ps):
        if name not in candidates or loss(pc,ca)<loss(candidates[name][0],ca):
            candidates[name]=(pc,ph,pars,ps)
    for alpha in np.linspace(0,1.5,31):
        record('damped',base[ca]*alpha,base[he]*alpha,dict(alpha=float(alpha)),base[he]*alpha)
    for mode,Z in [('yaw2',B),('raw_joint',A)]+[(f'hdc{d}',np.tanh(A@rng.choice((-1.,1.),size=(X.shape[1],d))/np.sqrt(X.shape[1]))) for d in (64,256,512)]:
        Z=np.column_stack((np.ones(len(Z)),Z));Aw=Z[fi]*w[:,None]
        for l in (.1,1.,10.,100.,1000.):
            inv=np.linalg.solve(Aw.T@Aw+l*np.eye(Aw.shape[1]),Aw.T)
            for beta in (0.,.25,.5,1.):
                r=Y-base*beta;W=inv@(r[fi]*w);S=inv@(r[shuffled]*w)
                pc=base[ca]*beta+Z[ca]@W;ph=base[he]*beta+Z[he]@W;ps=base[he]*beta+Z[he]@S
                record(mode,pc,ph,dict(lambda_=l,persistence_gain=beta),ps)
    selected=min(candidates,key=lambda k:loss(candidates[k][0],ca))
    out={}
    for mode,(pc,ph,pars,ps) in candidates.items():
        # Optional confidence cut with group-weighted CAL error, chosen
        # on CAL only; minimum 4 distinct actor sources per sign.
        costs=[]
        for cut in np.linspace(.2,2.,19):
            keep=abs(pc)>=cut
            if len(set(G[ca][keep&(pc>0)]))<4 or len(set(G[ca][keep&(pc<0)]))<4:continue
            correct=keep&(abs(Y[ca])>=.2)&(np.sign(Y[ca])==np.sign(pc))
            precision=float(np.sum(group_weights(ca)*correct)/np.sum(group_weights(ca)*keep))
            if precision>=.9:costs.append((float(cut),precision))
        gate=min(costs) if costs else None
        out[mode]=dict(cal_mse=loss(pc,ca),held=score(ph,he),mispaired=score(ps,he),parameters=pars,gate=gate,strict_held=score(ph,he,gate[0]) if gate else dict(admissions=0,correct=0,wrong=0))
    return dict(seed=seed,groups=[len(s) for s in sets],selected=selected,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=windows(rs);panels=[]
    for seed in range(217101,217152,10):
        r=panel(seed,X,Y,B,G,C);panels.append(r);print(seed,r['selected'],{m:round(v['held']['mse'],5) for m,v in r['arms'].items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='same prospective physical windows as M217; proper small damped and raw joint ridge baseline; actor CAL model choice and guard, group balanced source mispair',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
