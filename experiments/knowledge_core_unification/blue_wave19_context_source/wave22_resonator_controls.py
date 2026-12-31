"""Stronger matched-budget paired coordinate control and calibrated soft
observation likelihood. Same test draws as Wave22 resonator; no target-driven
role information. Leading dot-products matched, actual seconds reported.
"""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from .wave22_resonator import codes,generate,qualify,auxiliary,sign,score

def pair_search(B,z,cue,threshold,seed,steps=24):
    K,C,D=B.shape;n=len(z);rng=np.random.default_rng(seed);top,qual,_=auxiliary(B,cue,threshold)
    pairs=list(itertools.combinations(range(K),2));combo=np.asarray(list(itertools.product(range(C),repeat=2)))
    bank={(a,b):B[a,combo[:,0]]*B[b,combo[:,1]]for a,b in pairs}
    budget=K*C*steps*2;used=0;best=np.zeros((n,K),int);bs=np.full(n,-np.inf)
    ids=rng.integers(0,C,size=(n,K));ids[:,0]=np.where(qual,top,ids[:,0]);states=B[np.arange(K)[None,:],ids].copy()
    i=0
    while used+C*C<=budget:
        a,b=pairs[i%len(pairs)];other=[j for j in range(K)if j not in (a,b)]
        s=(z*np.prod(states[:,other],axis=1))@bank[a,b].T
        if a==0:s[qual[:,None]&(combo[None,:,0]!=top[:,None])]=-np.inf
        idx=s.argmax(axis=1);ids[:,a]=combo[idx,0];ids[:,b]=combo[idx,1];states[:,a]=B[a,ids[:,a]];states[:,b]=B[b,ids[:,b]]
        val=score(B,z,ids);ok=val>bs;best[ok]=ids[ok];bs[ok]=val[ok]
        used+=C*C;i+=1
        # Restarts after each full pair sweep. Retain the best objective.
        if i%len(pairs)==0:
            ids=rng.integers(0,C,size=(n,K));ids[:,0]=np.where(qual,top,ids[:,0]);states=B[np.arange(K)[None,:],ids].copy()
    while used+C<=budget:
        m=i%K;s=(z*np.prod(states[:,[j for j in range(K)if j!=m]],axis=1))@B[m].T;idx=s.argmax(axis=1)
        if m==0:idx=np.where(qual,top,idx)
        ids[:,m]=idx;states[:,m]=B[m,idx];val=score(B,z,ids);ok=val>bs;best[ok]=ids[ok];bs[ok]=val[ok];used+=C;i+=1
    assert used==budget
    return best,used*n

def soft_likelihood(B,cal):
    ids,z,cue=cal;physical=np.prod(B[np.arange(B.shape[0])[None,:],ids],axis=1)
    prob=(1+np.count_nonzero(z!=physical))/(2+z.size)
    aux=(1+np.count_nonzero(cue!=B[0,ids[:,0]]))/(2+cue.size)
    w=float(np.clip(np.log((1-aux)/aux)/np.log((1-prob)/prob),0,2))
    return w,prob,aux

def soft_solve(B,z,cue,weight,mode,seed,steps=24,restarts=3):
    K,C,D=B.shape;n=len(z);rng=np.random.default_rng(seed)
    sense=cue@B[0].T;best=np.zeros((n,K),int);bs=np.full(n,-np.inf);cost=0
    for restart in range(restarts):
        ids=rng.integers(0,C,size=(n,K));states=B[np.arange(K)[None,:],ids].copy()if mode=='coordinate'else np.tile(sign(B.mean(axis=1))[None,:,:],(n,1,1)).astype(np.float32)
        if mode!='coordinate'and restart:states=sign(states+rng.normal(0,.6,size=states.shape)).astype(np.float32)
        loops=(2 if mode=='coordinate'else 1)*(steps//restarts)
        for _ in range(loops):
            for m in range(K):
                s=(z*np.prod(states[:,[j for j in range(K)if j!=m]],axis=1))@B[m].T;cost+=n*C
                if m==0:s+=weight*sense
                idx=s.argmax(axis=1);ids[:,m]=idx
                if mode=='coordinate':states[:,m]=B[m,idx]
                else:states[:,m]=sign(s@B[m]);cost+=n*C
            val=score(B,z,ids)+weight*sense[np.arange(n),ids[:,0]];ok=val>bs;best[ok]=ids[ok];bs[ok]=val[ok]
    return best,cost

def audit(record):
    seed,K,C,D,noise,aux=(record[k]for k in ('seed','K','C','D','noise','aux_noise'));rng=np.random.default_rng(seed);B=codes(rng,K,C,D);cal=generate(rng,B,192,noise,aux);threshold=qualify(B,cal[0],cal[2]);ids,z,cue=generate(rng,B,record['n'],noise,aux)
    weight,p,a=soft_likelihood(B,cal);result=dict(seed=seed,K=K,C=C,D=D,noise=noise,aux_noise=aux,n=len(ids),cal_weight=weight,cal_bound_flip=p,cal_aux_flip=a,models={})
    for name,fn in [('paired_coordinate',lambda:pair_search(B,z,cue,threshold,seed+63)),('soft_resonator',lambda:soft_solve(B,z,cue,weight,'resonator',seed+63)),('soft_coordinate',lambda:soft_solve(B,z,cue,weight,'coordinate',seed+63))]:
        t=time.perf_counter();r,cost=fn();result['models'][name]=dict(exact=int(np.all(r==ids,axis=1).sum()),factors=int((r==ids).sum()),dot_products=cost,seconds=time.perf_counter()-t)
        assert cost==record['models']['resonator']['dot_products']
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for r in json.loads(a.source.read_text()):
        x=audit(r);res.append(x);a.out.write_text(json.dumps(res,indent=2,allow_nan=False));print(x['seed'],x['K'],x['C'],x['D'],[(k,v['exact'])for k,v in x['models'].items()],flush=True)
