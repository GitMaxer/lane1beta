"""M239: measured future direction decodability of *learned* prospective
M (not a raw whole-episode field). Train predictor on prior .5s -> later
.75s observations; every FIT probe field comes from out-of-actor prediction,
HELD only prior. Fixed 47D field and 14D reliability/PCA/random charts,
balanced native-sized source panels and all active held windows. Diagnostic
probe only; no native decoder mutation or label input.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
def source_fields(seed,X,Yraw,B,G):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def w(ix):
        _,rev,cnt=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/cnt[rev]
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=w(ix)))
    scale=np.maximum(np.sqrt(np.average(Yraw[fi]**2,axis=0,weights=w(fi))),.05);Y=Yraw/scale;B=B[:,1]/scale
    mu=np.average(X[fi],axis=0,weights=w(fi));sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w(fi))),.05);A=(X-mu)/sd;Z=np.column_stack((np.ones(len(X)),A))
    def fit(ix,l,mis=False):
        wt=w(ix);beta=np.clip(np.sum(wt[:,None]*B[ix]*Y[ix],axis=0)/np.maximum(np.sum(wt[:,None]*B[ix]**2,axis=0),1e-12),0,1.5)
        z=B*beta;r=Y-z;sw=np.sqrt(wt/wt.mean());a=Z[ix]*sw[:,None];target=r[ix]
        if mis:
            order=np.argsort(G[ix],kind='stable');shift=int(max(np.unique(G[ix],return_counts=True)[1]));assert shift*2<=len(ix)
            sh=np.empty(len(ix),dtype=int);sh[order]=ix[np.roll(order,shift)];assert np.all(G[sh]!=G[ix]);target=r[sh]
        W=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(target*sw[:,None]))
        return z,z+Z@W
    opts=[]
    for l in (.1,1.,10.,100.,1000.):
        b,p=fit(fi,l);opts.append((loss(p[ca],ca),l,b,p))
    _,l,base,pred=min(opts,key=lambda x:(x[0],x[1]));_,sham=fit(fi,l,mis=True)
    fg=list(rng.permutation(sorted(sets[0])));witnessB=np.zeros_like(Y[fi]);witnessP=np.zeros_like(Y[fi]);witnessS=np.zeros_like(Y[fi])
    for block in np.array_split(fg,4):
        held=np.isin(G[fi],block);b,p=fit(fi[~held],l);_,ss=fit(fi[~held],l,mis=True);witnessB[held]=b[fi[held]];witnessP[held]=p[fi[held]];witnessS[held]=ss[fi[held]]
    E=Y[fi]-witnessB;F=Y[fi]-witnessP;wt=w(fi);wt=wt/wt.sum();cov=E.T@(E*wt[:,None])-F.T@(F*wt[:,None]);_,U=np.linalg.eigh((cov+cov.T)/2);U=U[:,-14:]
    C=Y[fi].T@(Y[fi]*wt[:,None]);_,PCA=np.linalg.eigh(C);PCA=PCA[:,-14:];R,_=np.linalg.qr(rng.normal(size=(Y.shape[1],14)))
    # FIT fields never use their own actor to learn the physical predictor.
    pred[fi]=witnessP;base[fi]=witnessB;sham[fi]=witnessS
    return dict(seed=seed,groups=[len(z) for z in sets],fi=fi,ca=ca,he=he,base=base,pred=pred,sham=sham,raw=A,scale=scale,bases={'reliable':U,'pca':PCA,'random':R},lambda_=l)
def select_panels(seed,Y,G,ix,count,dead=.35):
    rng=np.random.default_rng(seed);out=[]
    for sign in (-1,1):
        ids=ix[Y[ix,-1]*sign>=dead];seen=set()
        for i in rng.permutation(ids):
            if G[i] in seen:continue
            out.append(i);seen.add(G[i])
            if len(seen)>=count:break
    return np.asarray(out,dtype=int)
def run(seed,X,Y,B,G):
    m=source_fields(seed,X,Y,B,G);fi,ca,he=m['fi'],m['ca'],m['he']
    train=select_panels(seed+23900,Y,G,fi,12);test=select_panels(seed+23901,Y,G,he,4)
    if len(train)<12 or len(test)<4:return dict(seed=seed,qualified=False,counts=[len(train),len(test)])
    targ=np.sign(Y[:,-1]);active=abs(Y[:,-1])>=.35;allH=he[active[he]]
    def normalize(F):return F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    out={}
    for name,F in [('raw_prior',normalize(m['raw'])),('pred47',normalize(m['pred'])),('mispaired47',normalize(m['sham'])),('damp47',normalize(m['base']))]+[(name,normalize(m['pred']@V)) for name,V in m['bases'].items()]:
        A=np.column_stack((F,np.ones(len(F))));Gf=G[train]
        order=np.argsort(Gf,kind='stable');shift=int(max(np.unique(Gf,return_counts=True)[1]));assert shift*2<=len(train)
        sh=np.empty(len(train),dtype=int);sh[order]=np.roll(order,shift);assert np.all(Gf[sh]!=Gf)
        def fit(ids,l,T):
            q=A[ids];return q.T@np.linalg.solve(q@q.T+l*np.eye(len(q)),T)
        def score(W,ids):
            p=A[ids]@W;t=targ[ids]
            return dict(n=len(ids),correct=int((np.sign(p)==t).sum()),margin=float(np.mean(p*t)))
        # Only CAL active sources choose ridge regularization.
        cal=ca[active[ca]]
        l=max((.01,.1,1.,10.),key=lambda l:(score(fit(train,l,targ[train]),cal)['correct'],score(fit(train,l,targ[train]),cal)['margin']))
        W=fit(train,l,targ[train]);S=fit(train,l,targ[train][sh])
        out[name]=dict(lambda_=l,fit=score(W,train),cal=score(W,cal),held=score(W,test),all_held=score(W,allH),mispaired_label=score(S,test),mispaired_all=score(S,allH))
    direct=lambda ix:dict(n=len(ix),correct=int((np.sign(m['pred'][ix,-1])==targ[ix]).sum()))
    return dict(seed=seed,qualified=True,train=len(train),held=len(test),all_held=len(allH),groups=m['groups'],direct_numeric_sign=direct(test),direct_all=direct(allH),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G);panels.append(r);print(seed,r.get('direct_numeric_sign'),{k:(z['held']['correct'],z['mispaired_label']['correct'],z['all_held']['correct']) for k,z in r.get('arms',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='prospective source actor crossfit field, future measured yaw direction only audit/teacher, 24 FIT and up to 8 held actor-distinct balanced source panel, full fields and fixed rank14 probes; no native output edits',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
