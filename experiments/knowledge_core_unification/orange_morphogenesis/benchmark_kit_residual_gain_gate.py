"""M235: prospective source-reliability gain for the 14D physical update.
An out-of-actor FIT prediction estimates expected benefit H=E·D and
cost C=||D||² of a proposed correction D. For squared error the optimum
alpha=clip(E[H]/E[C],0,1). Condition on real past geometry using at most
one nearest independent actor per vote. CAL selects policies; HELD never
chooses gain or source. Fallback to zero update remains explicit.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_angular_hypotheses import source_neighbors,normalized

def run(seed,X,Y,B,G):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def w(ix):
        _,rev,cnt=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/cnt[rev]
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=w(ix)))
    scale=np.maximum(np.sqrt(np.average(Y[fi]**2,axis=0,weights=w(fi))),.05);Y=Y/scale;B=B[:,1]/scale
    mu=np.average(X[fi],axis=0,weights=w(fi));sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w(fi))),.05);A=(X-mu)/sd
    Z=np.column_stack((np.ones(len(X)),A))
    def fit(ix,l):
        wt=w(ix);beta=np.clip(np.sum(wt[:,None]*B[ix]*Y[ix],axis=0)/np.maximum(np.sum(wt[:,None]*B[ix]**2,axis=0),1e-12),0,1.5)
        z=B*beta;r=Y-z;sw=np.sqrt(wt/wt.mean());a=Z[ix]*sw[:,None];W=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(r[ix]*sw[:,None]))
        return z,z+Z@W
    options=[]
    for l in (.1,1.,10.,100.,1000.):
        b,p=fit(fi,l);options.append((loss(p[ca],ca),l,b,p))
    _,l,base,pred=min(options,key=lambda x:(x[0],x[1]))
    fg=list(rng.permutation(sorted(sets[0])));witnessB=np.zeros_like(Y[fi]);witnessP=np.zeros_like(Y[fi])
    for block in np.array_split(fg,4):
        held=np.isin(G[fi],block);b,p=fit(fi[~held],l);witnessB[held]=b[fi[held]];witnessP[held]=p[fi[held]]
    E=Y[fi]-witnessB;F=Y[fi]-witnessP;wt=w(fi);wt=wt/wt.sum()
    cov=E.T@(E*wt[:,None])-F.T@(F*wt[:,None]);_,U=np.linalg.eigh((cov+cov.T)/2);U=U[:,-14:]
    train_d=(witnessP-witnessB)@U@U.T;D=(pred-base)@U@U.T
    H=np.sum(E*train_d,axis=1);C=np.sum(train_d*train_d,axis=1)
    global_h=float(wt@H);global_c=float(wt@C);g=float(np.clip(global_h/max(global_c,1e-12),0.,1.))
    # group-balanced nearest prior state geometry, no future input.
    _,_,vt=np.linalg.svd(A[fi]*np.sqrt(w(fi))[:,None],full_matrices=False)
    Fz=normalized(np.column_stack((A@vt[:16].T,np.ones(len(A)))))
    ci,cs=source_neighbors(Fz[ca],Fz[fi],G[fi]);hi,hs=source_neighbors(Fz[he],Fz[fi],G[fi])
    # Matched bijective source misassociation control.
    order=np.argsort(G[fi],kind='stable');shift=int(max(np.unique(G[fi],return_counts=True)[1]));assert shift*2<=len(fi)
    sh=np.empty(len(fi),dtype=int);sh[order]=np.roll(order,shift);assert np.all(G[fi][sh]!=G[fi])
    def gains(idx,sim,k,temp,prior,agree,numer,denom):
        ord=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        q=np.take_along_axis(idx,ord,axis=1);z=np.take_along_axis(sim,ord,axis=1);a=np.exp((z-z[:,:1])/temp);a/=a.sum(1,keepdims=True)
        h=(a*numer[q]).sum(1);c=(a*denom[q]).sum(1);support=(a*(numer[q]>.5*denom[q])).sum(1)
        alpha=np.clip((h+prior*global_h)/np.maximum(c+prior*global_c,1e-12),0.,1.)
        return alpha*(support>=agree)
    opts=[]
    for k in (3,6,12,24):
        for temp in (.05,.2,.6):
            for prior in (0.,.5,2.):
                for agree in (0.,.5,.7):
                    gc=gains(ci,cs,k,temp,prior,agree,H,C);gh=gains(hi,hs,k,temp,prior,agree,H,C);gs=gains(hi,hs,k,temp,prior,agree,H[sh],C[sh])
                    opts.append((loss(base[ca]+gc[:,None]*D[ca],ca),k,temp,prior,agree,gc,gh,gs))
    cost,k,temp,prior,agree,gc,gh,gs=min(opts,key=lambda x:(x[0],x[1],x[2],x[3],x[4]))
    static=min(np.linspace(0,1,21),key=lambda a:loss(base[ca]+a*D[ca],ca))
    # CAL can refuse conditional policy in favor of simple one. Also audit
    # local-guard variant with strict actor-level majority improvement.
    candidates={'zero':(np.zeros(len(ca)),np.zeros(len(he))),'full':(np.ones(len(ca)),np.ones(len(he))),'fit_global':(np.full(len(ca),g),np.full(len(he),g)),'cal_static':(np.full(len(ca),static),np.full(len(he),static)),'local':(gc,gh)}
    def metrics(ah,ix):
        p=base[ix]+ah[:,None]*D[ix];e=np.mean((p-Y[ix])**2,axis=1);b=np.mean((base[ix]-Y[ix])**2,axis=1)
        ratio=e/np.maximum(b,1e-12)
        return dict(mse=loss(p,ix),median_ratio=float(np.median(ratio)),p95_ratio=float(np.quantile(ratio,.95)),improved=int(np.sum(e<b-1e-12)),hurt=int(np.sum(e>b+1e-12)),no_change=int(np.sum(abs(e-b)<=1e-12)),nonzero=int(np.sum(ah>1e-12)),mean_gain=float(np.mean(ah)))
    arms={}
    for m,(cc,hh) in candidates.items():
        arms[m]=dict(cal_mse=loss(base[ca]+cc[:,None]*D[ca],ca),held=metrics(hh,he))
    chosen=min(arms,key=lambda name:(arms[name]['cal_mse'],name))
    return dict(seed=seed,groups=[len(s) for s in sets],lambda_=l,selected=chosen,local_parameters=dict(k=k,temp=temp,prior=prior,agree=agree),fit_global_gain=g,cal_static_gain=float(static),arms=arms,local_mispaired=metrics(gs,he))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G);panels.append(r);print(seed,r['selected'],r['local_parameters'],r['arms'],flush=True)
    a.out.write_text(json.dumps(dict(scope='FIT out-of-actor source calibration of predicted physical residual gain, local one actor one vote, CAL selection and held past-only physical cues; no runtime/semantic claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
