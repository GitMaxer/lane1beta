"""M201 exact dual/low rank protected effect solve, no full null-space solve.\nActual motion-caption observations. Storage counts are logical solver\ncoordinates, not whole-organism memory or energy.\n"""
import argparse,json,hashlib,time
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
        # The old span Q remains a necessary fixed certificate. Project
        # only observed new source rows, solve in their dual Gram instead
        # of allocating all free basis directions.
        Q=V[:rank].T;Bp=B-(B@Q)@Q.T
        def primal(B,R):
            if not free:return np.zeros((d,3))
            T=B@Z
            return Z@np.linalg.solve(T.T@T+ridge*np.eye(free),T.T@R)
        def dual(Bp,R):
            return Bp.T@np.linalg.solve(Bp@Bp.T+ridge*np.eye(len(Bp)),R)
        def reduced(Bp,R):
            u,s,v=np.linalg.svd(Bp,full_matrices=False)
            k=int(np.sum(s>max(Bp.shape)*np.finfo(float).eps*max(1.,s[0])))
            if not k:return np.zeros((d,3)),k
            return v[:k].T@((s[:k]/(s[:k]**2+ridge))[:,None]*(u[:,:k].T@R)),k
        times={'primal':[],'dual':[],'reduced':[]}
        for rep in range(7):
            t=time.perf_counter();P=primal(B,R);times['primal'].append(time.perf_counter()-t)
            t=time.perf_counter();Pd=dual(Bp,R);times['dual'].append(time.perf_counter()-t)
            t=time.perf_counter();Pr,k=reduced(Bp,R);times['reduced'].append(time.perf_counter()-t)
        err=float(max(np.max(abs(P-Pd)),np.max(abs(P-Pr))))
        assert err<1e-9 and np.max(abs(A@Pd))<1e-9
        # Retire actual observed source and recompute reduced/dual exactly.
        keep=np.arange(len(B))!=0
        p2=primal(B[keep],R[keep]);d2=dual(Bp[keep],R[keep]);r2,k2=reduced(Bp[keep],R[keep])
        err2=float(max(np.max(abs(p2-d2)),np.max(abs(p2-r2))))
        assert err2<1e-9 and np.max(abs(A@d2))<1e-9
        out[str(d)]=dict(old_rank=rank,free=free,new_rank=k,new_rank_after_retire=k2,old_protection_error=float(np.max(abs(A@Pd))),solver_error=err,retirement_error=err2,field_error=float(np.max(abs(B@(P-Pd)))),time_median={m:float(np.median(v)) for m,v in times.items()},logical_old_certificate=d*rank,logical_full_free_basis=d*free,logical_primal_solver=free*free,logical_dual_rows=len(B)*d,logical_dual_solver=len(B)*len(B),logical_reduced_basis=d*k,logical_reduced_solver=k*k)
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},caption_counts=dict(old=len(old),support=len(support),alternate=len(alternate),external=len(external)),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (200101,200111,200121,200131,200141,200151):
        v=run(seed,rs,cache);panels.append(v);print(seed,{d:(z['free'],z['new_rank'],z['solver_error'],z['time_median']) for d,z in v.get('results',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='exact full-null primal versus dual/reduced projected source solve on natural KIT signed effects; old span protected; source retirement',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
