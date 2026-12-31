"""M226: source-balanced conditional reliability charts for limited physical
branch rank. Local charts are discovered solely from actual prior sensor
geometry; error-reduction covariance uses out-of-actor FIT forecasts. CAL
may reject each local chart and fall back to global 14D. Same 14 active
directions, explicitly report extra stored basis size; no future features.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records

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
    E=Y[fi]-witnessB;F=Y[fi]-witnessP
    def basis(mask):
        e=E[mask];f=F[mask];wt=w(fi[mask]);wt/=wt.sum();D=e.T@(e*wt[:,None])-f.T@(f*wt[:,None]);ev,U=np.linalg.eigh((D+D.T)/2)
        return U[:,-14:]
    global_basis=basis(np.ones(len(fi),bool))
    delta=pred-base
    gp=base+(delta@global_basis)@global_basis.T
    # Actor-balanced unsupervised FIT state PCA; local charts never
    # consider outcome when establishing cluster memberships.
    sw=np.sqrt(w(fi));_,_,vt=np.linalg.svd(A[fi]*sw[:,None],full_matrices=False)
    features=A@vt[:16].T
    # Euclidean clustering on measured physical state, equal actor weight.
    def kmeans(k):
        centers=features[rng.choice(fi,k,replace=False)].copy()
        wt=w(fi)
        for _ in range(25):
            d=np.sum((features[fi,None,:]-centers[None,:,:])**2,axis=2);lab=np.argmin(d,axis=1)
            nxt=centers.copy()
            for j in range(k):
                sel=lab==j
                if sel.any():nxt[j]=np.average(features[fi][sel],axis=0,weights=wt[sel])
            if np.max(abs(nxt-centers))<1e-9:break
            centers=nxt
        ds=np.sum((features[:,None,:]-centers[None,:,:])**2,axis=2)
        return np.argmin(ds,axis=1),ds.min(1)
    results={}
    for k in (2,4,8):
        lab,dist=kmeans(k);local=gp.copy();unconditional=gp.copy();enabled=[];detail=[]
        for j in range(k):
            fmask=lab[fi]==j;cc=ca[lab[ca]==j];hh=he[lab[he]==j]
            nfit=len(set(G[fi][fmask]));ncal=len(set(G[cc]))
            if nfit<4 or ncal<3 or fmask.sum()<28:continue
            v=basis(fmask);candidate=base+(delta@v)@v.T
            ii=np.flatnonzero(lab==j);unconditional[ii]=candidate[ii]
            # CAL must improve >1% and a majority actor groups must improve;
            # independent source confidence radius bounded by FIT cluster.
            threshold=float(np.quantile(dist[fi][fmask],.95));valid=cc[dist[cc]<=threshold]
            if len(set(G[valid]))<3:continue
            improved=[loss(candidate[valid[G[valid]==g]],valid[G[valid]==g]) < loss(gp[valid[G[valid]==g]],valid[G[valid]==g]) for g in set(G[valid])]
            accept=loss(candidate[valid],valid)<.99*loss(gp[valid],valid) and sum(improved)>len(improved)/2
            applied=ii[dist[ii]<=threshold]
            if accept:local[applied]=candidate[applied];enabled.append(j)
            detail.append(dict(cluster=j,fit_groups=nfit,cal_groups=ncal,held=len(hh),accepted=bool(accept),cal_global=loss(gp[valid],valid),cal_local=loss(candidate[valid],valid),held_applied=int(np.sum((lab[he]==j)&(dist[he]<=threshold))) if accept else 0))
        results[str(k)]=dict(cal_mse=loss(local[ca],ca),held_mse=loss(local[he],he),unconditional_held=loss(unconditional[he],he),enabled=enabled,stored_basis_coords=(1+len(enabled))*14*47,active_rank=14,detail=detail)
    best=min(results,key=lambda k:(results[k]['cal_mse'],results[k]['stored_basis_coords']))
    return dict(seed=seed,lambda_=l,base_held=loss(base[he],he),global_rank14=loss(gp[he],he),global_cal=loss(gp[ca],ca),full=loss(pred[he],he),selected=best,arms=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G);panels.append(r);print(seed,r['global_rank14'],r['selected'],r['arms'][r['selected']],flush=True)
    a.out.write_text(json.dumps(dict(scope='conditional source-reliability charts on actual prior geometry, 14 active directions, FIT actor crossfold covariance, CAL gate and source radius, HELD original 47D MSE; no runtime owner activation',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
