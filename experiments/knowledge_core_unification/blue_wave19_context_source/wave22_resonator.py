"""Role-factor resonator vs strong fixed-budget coordinate search.
Inspired by Frady et al. arXiv:2007.03748 / Kent et al. arXiv:1906.11684.
Detached noisy bound-vector inversion; not native learning, not superiority
over explicit typed metadata (that is a different observation channel).
All methods share factor codebooks, bound signal, partial measured cue,
dot-product budget, independent calibration and fresh held combinations.
"""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np

def sign(x):return np.where(x>=0,1.,-1.)
def codes(rng,K,C,D):return rng.choice([-1.,1.],size=(K,C,D)).astype(np.float32)
def generate(rng,B,n,noise,aux_noise):
    K,C,D=B.shape;ids=rng.integers(0,C,size=(n,K));y=np.prod(B[np.arange(K)[None,:],ids],axis=1)
    z=y*np.where(rng.random((n,D))<noise,-1,1)
    # Independent noisy sensor view of role0, not externally supplied correct ID.
    cue=B[0,ids[:,0]]*np.where(rng.random((n,D))<aux_noise,-1,1)
    return ids,z.astype(np.float32),cue.astype(np.float32)
def qualify(B,ids,cue,min_precision=.98):
    s=cue@B[0].T/B.shape[2];o=np.argsort(s,axis=1);top=o[:,-1];gap=s[np.arange(len(s)),top]-s[np.arange(len(s)),o[:,-2]]
    # Calibration-only choice; conservative empirical gate; not coverage theorem.
    for t in (.05,.10,.15,.20,.25,.30,.40):
        ok=gap>=t
        if ok.sum()>=16 and np.mean(top[ok]==ids[ok,0])>=min_precision:return t
    return float('inf')
def auxiliary(B,cue,threshold):
    s=cue@B[0].T/B.shape[2];o=np.argsort(s,axis=1);top=o[:,-1];gap=s[np.arange(len(s)),top]-s[np.arange(len(s)),o[:,-2]]
    return top,gap>=threshold,s
def score(B,z,idx):
    return np.sum(z*np.prod(B[np.arange(B.shape[0])[None,:],idx],axis=1),axis=1)
def solve(B,z,cue,threshold,mode,seed,steps=24,restarts=3):
    K,C,D=B.shape;n=len(z);rng=np.random.default_rng(seed)
    top,qualified,sense=auxiliary(B,cue,threshold)
    best=np.full((n,K),0,int);best_score=np.full(n,-np.inf);dot_cost=0
    # Same total update passes/role regardless of early convergence. Equal
    # cost incl. cleanup scores; resonator projection cost counted as second
    # matmul, so coordinate control gets twice the coordinate updates.
    for restart in range(restarts):
        if mode=='coordinate':
            ids=rng.integers(0,C,size=(n,K));ids[:,0]=np.where(qualified,top,ids[:,0]);states=B[np.arange(K)[None,:],ids].copy()
            loops=2*(steps//restarts)
        else:
            ids=rng.integers(0,C,size=(n,K));states=np.tile(sign(B.mean(axis=1))[None,:,:],(n,1,1)).astype(np.float32)
            if restart:states=sign(states+rng.normal(0,.6,size=states.shape)).astype(np.float32)
            states[:,0]=np.where(qualified[:,None],B[0,top],states[:,0]);loops=steps//restarts
        for _ in range(loops):
            for m in range(K):
                prod=np.prod(states[:,[j for j in range(K)if j!=m]],axis=1)
                s=(z*prod)@B[m].T;dot_cost+=n*C
                if mode=='coordinate':
                    idx=s.argmax(axis=1);states[:,m]=B[m,idx];ids[:,m]=idx
                else:
                    # Resonator projection/cleanup: soft superposition in
                    # factor codebook followed by bipolar nonlinear dynamics.
                    states[:,m]=sign(s@B[m]);dot_cost+=n*C
                    ids[:,m]=s.argmax(axis=1)
                if m==0:
                    states[:,m]=np.where(qualified[:,None],B[0,top],states[:,m]);ids[:,m]=np.where(qualified,top,ids[:,m])
            sc=score(B,z,ids);ok=sc>best_score
            best_score[ok]=sc[ok];best[ok]=ids[ok]
    return best,best_score,dot_cost,qualified,top
def exact_small(B,z,cue,threshold):
    K,C,D=B.shape
    combos=np.asarray(list(itertools.product(range(C),repeat=K)));b=np.prod(B[np.arange(K)[None,:],combos],axis=1)
    top,qual,_=auxiliary(B,cue,threshold);s=z@b.T
    mask=qual[:,None]&(combos[None,:,0]!=top[:,None]);s[mask]=-np.inf
    return combos[s.argmax(axis=1)],len(z)*len(combos)
def audit(seed,K,C,D,noise,aux_noise,n=96):
    rng=np.random.default_rng(seed);B=codes(rng,K,C,D)
    cal=generate(rng,B,192,noise,aux_noise);threshold=qualify(B,cal[0],cal[2]);ids,z,cue=generate(rng,B,n,noise,aux_noise)
    # One held tuple draw never used to fit codebooks or gate.
    res=dict(seed=seed,K=K,C=C,D=D,noise=noise,aux_noise=aux_noise,n=n,cal_threshold=None if not np.isfinite(threshold)else threshold,codebook_bytes=B.nbytes,explicit_tuple_identity_bits=float(K*np.log2(C)),models={})
    for mode in ('resonator','coordinate'):
        t=time.perf_counter();p,sc,cost,qualified,top=solve(B,z,cue,threshold,mode,seed+63);elapsed=time.perf_counter()-t
        res['models'][mode]=dict(exact=int(np.all(p==ids,axis=1).sum()),factors=int((p==ids).sum()),score_mean=float(np.mean(sc)),dot_products=cost,seconds=elapsed,aux_qualified=int(qualified.sum()),aux_correct=int((qualified&(top==ids[:,0])).sum()))
    assert res['models']['resonator']['dot_products']==res['models']['coordinate']['dot_products']
    if C**K<=4096:
        t=time.perf_counter();p,cost=exact_small(B,z,cue,threshold);res['models']['exact_enumeration']=dict(exact=int(np.all(p==ids,axis=1).sum()),factors=int((p==ids).sum()),dot_products=cost,seconds=time.perf_counter()-t)
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11601,11603,11609,11611):
        for K,C,D,noise,aux in ((3,8,256,.05,.22),(3,16,256,.15,.22),(3,16,512,.15,.40),(4,16,512,.08,.28),(4,32,512,.15,.40),(4,32,1024,.15,.28)):
            r=audit(seed,K,C,D,noise,aux);rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,K,C,D,[(m,x['exact'])for m,x in r['models'].items()],flush=True)
