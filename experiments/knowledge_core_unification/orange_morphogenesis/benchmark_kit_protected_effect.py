"""M200 append new witnessed signed physical effect while protecting entire
old observed cue span. Actual KIT human captions; first observed caption
per new source, alternate captions held; different subject groups.
Frozen base W plus residual in exact nullspace of old cues, no semantic
class IDs. Source revocation rebuilds only residual state.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.5*len(groups));ns=int(.25*len(groups));sets=[set(groups[:nf]),set(groups[nf:nf+ns]),set(groups[nf+ns:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('base','new','external'),sets)}
    fi,su,he=(split[k] for k in ('base','new','external'))
    Y=np.stack([effect(r) for r in rs]);scale=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4]);Y=Y/scale
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    old=[(i,q) for i in fi for q in caps[i]]
    support=[(i,caps[i][0]) for i in su if caps[i]];alternate=[(i,q) for i in su for q in caps[i][1:]]
    external=[(i,q) for i in he for q in caps[i]]
    if min(map(len,(old,support,alternate,external)))<8:return dict(seed=seed,qualified=False)
    # All old and observed new first-captions allowed in vocabulary; held
    # alternate/external never determine IDF or random representation.
    vv=sorted({v for i,q in old+support for v in features(q,'context_sparse')});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
    for i,q in old:
        for t in set(features(q,'context_sparse')):df[vi[t]]+=1
    idf=np.log((len(old)+1)/(df+1))+1
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).choice((-1.,1.),size=512) for t in vv])
    def cue(q,d):
        if d==64:return cache[q]['native64']
        v=np.zeros(len(vi))
        for t in features(q,'context_sparse'):
            if t in vi:v[vi[t]]+=1
        z=(v*idf)@H[:,:d]
        return unit(z) if np.linalg.norm(z)>1e-12 else np.zeros(d)
    def score(p,idx):
        y=Y[idx];e=np.mean((p-y)**2,axis=1)
        return dict(n=len(idx),mse=float(np.mean(e)),mean_cosine=float(np.mean(np.sum(p*y,axis=1)/np.maximum(np.linalg.norm(p,axis=1)*np.linalg.norm(y,axis=1),1e-12))))
    out={}
    for d in (64,128,256,512):
        A=np.stack([cue(q,d) for i,q in old]);B=np.stack([cue(q,d) for i,q in support]);C=np.stack([cue(q,d) for i,q in alternate]);E=np.stack([cue(q,d) for i,q in external])
        ai,bi,ci,ei=(np.array([i for i,q in z]) for z in (old,support,alternate,external))
        wt=np.sqrt([1/len(caps[i]) for i in ai]);Aw=A*wt[:,None];Yw=Y[ai]*wt[:,None];ridge=.2
        W0=np.linalg.solve(Aw.T@Aw+ridge*np.eye(d),Aw.T@Yw)
        _,sing,V=np.linalg.svd(A,full_matrices=True);rank=int(np.sum(sing>max(A.shape)*np.finfo(float).eps*sing[0]));Z=V[rank:].T;free=Z.shape[1]
        R=Y[bi]-B@W0
        # Unprotected and protected residuals use exactly same observed
        # source, weight and ridge; matched vs deranged target control.
        def fit(X,T,mask):
            if X.shape[1]==0:return np.zeros((0,3))
            return np.linalg.solve(X[mask].T@X[mask]+ridge*np.eye(X.shape[1]),X[mask].T@T[mask])
        mask=np.ones(len(B),bool)
        D=fit(B,R,mask)
        P=Z@fit(B@Z,R,mask)
        order=list(rng.permutation(len(B)));perm=dict(zip(order,order[1:]+order[:1]));wrong=Y[bi[[perm[i] for i in range(len(B))]]]-B@W0
        sham=Z@fit(B@Z,wrong,mask)
        total=np.linalg.solve(Aw.T@Aw+B.T@B+ridge*np.eye(d),Aw.T@Yw+B.T@Y[bi])
        def metrics(W):
            return dict(old=score(A@W,ai),observed_new=score(B@W,bi),unseen_alternate=score(C@W,ci),external=score(E@W,ei),old_prediction_delta=float(np.max(abs(A@W-A@W0))))
        modes={k:metrics(w) for k,w in (('base',W0),('unprotected',W0+D),('protected',W0+P),('protected_deranged',W0+sham),('joint_cold',total))}
        assert modes['protected']['old_prediction_delta']<1e-9
        # Retire one real observed source contribution, stable fixed
        # protected span and independent recomputation (no new old basis).
        victim=0;mask[victim]=False;P2=Z@fit(B@Z,R,mask)
        assert np.max(abs(A@(W0+P2)-A@W0))<1e-9
        after=metrics(W0+P2)
        out[str(d)]=dict(rank=rank,free=free,mean_projected_energy=float(np.mean(np.sum((B@Z)**2,axis=1))),min_projected_energy=float(np.min(np.sum((B@Z)**2,axis=1))),modes=modes,after_retire=after,protected_old_exact_tolerance=True,retired_query_delta=float(np.linalg.norm(B[victim]@(P2-P))))
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},caption_counts=dict(old=len(old),support=len(support),alternate=len(alternate),external=len(external)),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (200101,200111,200121,200131,200141,200151):
        v=run(seed,rs,cache);panels.append(v);print(seed,{d:(z['free'],z['modes']['protected']['observed_new']['mse'],z['modes']['base']['observed_new']['mse']) for d,z in v.get('results',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='real measured signed physical effect source learning, frozen old full cue span, independent new actor clips, first observed caption vs held alternate, source retirement',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
