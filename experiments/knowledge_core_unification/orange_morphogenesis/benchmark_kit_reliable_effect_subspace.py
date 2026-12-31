"""M224: reliability-shaped predictive subspace for 47D physical M.
FIT actor cross-split estimates improvement covariance, rather than
assuming the largest variance directions are predictable. CAL selects
rank/gain; independent HELD tests original-space MSE and retained signal.
No label/category or future raw input. Useful directions can later be
expressed as bounded physical branch afferents, not a decoder output.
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
    mu=np.average(X[fi],axis=0,weights=w(fi));sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w(fi))),.05);A=np.column_stack((np.ones(len(X)),(X-mu)/sd))
    def fit(ix,l):
        wt=w(ix);beta=np.clip(np.sum(wt[:,None]*B[ix]*Y[ix],axis=0)/np.maximum(np.sum(wt[:,None]*B[ix]**2,axis=0),1e-12),0,1.5)
        z=B*beta;r=Y-z;sw=np.sqrt(wt/wt.mean());a=A[ix]*sw[:,None];W=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(r[ix]*sw[:,None]))
        return z,z+A@W
    options=[]
    for l in (.1,1.,10.,100.,1000.):
        b,p=fit(fi,l);options.append((loss(p[ca],ca),l,b,p))
    _,l,base,pred=min(options,key=lambda x:(x[0],x[1]))
    # Cross-fit each FIT actor block, so direction utility is estimated
    # on observed effects not used to fit that fold's predictor.
    fg=list(rng.permutation(sorted(sets[0])));witnessB=np.zeros_like(Y[fi]);witnessP=np.zeros_like(Y[fi])
    for block in np.array_split(fg,4):
        held=np.isin(G[fi],block);b,p=fit(fi[~held],l);witnessB[held]=b[fi[held]];witnessP[held]=p[fi[held]]
    E=Y[fi]-witnessB;F=Y[fi]-witnessP;wt=w(fi);wt=wt/wt.sum()
    # Eigenvectors of reduction in expected covariance: a direction is
    # valuable only if the predictor reduces its held source error.
    D=E.T@(E*wt[:,None])-F.T@(F*wt[:,None]);ev,U=np.linalg.eigh((D+D.T)/2);U=U[:,::-1];ev=ev[::-1]
    C=Y[fi].T@(Y[fi]*wt[:,None]);_,PCA=np.linalg.eigh(C);PCA=PCA[:,::-1]
    R,_=np.linalg.qr(rng.normal(size=(Y.shape[1],Y.shape[1])))
    def metrics(p,ix):
        return dict(mse=loss(p,ix),amplitude=float(np.average(np.sum(p*p,axis=1),weights=w(ix))),truth_amplitude=float(np.average(np.sum(Y[ix]**2,axis=1),weights=w(ix))))
    result={}
    for mode,basis in [('reliable',U),('pca',PCA),('random',R)]:
        choices=[]
        for k in (0,2,4,8,14,24,47):
            V=basis[:,:k]
            d=(pred-base)@V@V.T
            for gain in (0.,.25,.5,1.):
                pc=base[ca]+gain*d[ca];ph=base[he]+gain*d[he]
                choices.append((loss(pc,ca),k,gain,ph))
        cost,k,gain,ph=min(choices,key=lambda q:(q[0],q[1],q[2]));result[mode]=dict(cal_mse=cost,rank=k,gain=gain,held=metrics(ph,he))
    # Equal fixed branch-like rank 14, no CAL dimension selection; compare
    # original-space prediction error with damping outside the subspace.
    r14={name:metrics(base[he]+((pred-base)[he]@basis[:,:14])@basis[:,:14].T,he) for name,basis in [('reliable',U),('pca',PCA),('random',R)]}
    return dict(seed=seed,lambda_=l,positive_reliable_axes=int(np.sum(ev>0)),fit_crossfold_eigenvalues=ev.tolist(),held_base=metrics(base[he],he),held_all=metrics(pred[he],he),arms=result,rank14=r14)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G);panels.append(r);print(seed,r['positive_reliable_axes'],r['held_base']['mse'],r['held_all']['mse'],r['arms'],flush=True)
    a.out.write_text(json.dumps(dict(scope='reliability signed covariance improvement on FIT out-of-actor predictions; CAL rank/gain; HELD original 47D reconstruction with branch-like rank budget, no native activation',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
