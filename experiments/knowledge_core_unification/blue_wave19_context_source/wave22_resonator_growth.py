"""Append-only role codebook growth with frozen old representations and
independent noisy queries; measures actual read competition after growth.
Detached mathematical memory, not learned source semantics or native efficacy.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wave22_resonator import codes,generate,qualify,solve
from .wave22_resonator_hybrid import hybrid

def measure(B,ids,z,cue,threshold,seed,steps):
    p,_,cost,q,top=solve(B,z,cue,threshold,'resonator',seed,steps=steps)
    return dict(exact=int(np.all(p==ids,axis=1).sum()),factors=int((p==ids).sum()),dots=int(cost),aux_qualified=int(q.sum()),aux_correct=int((q&(top==ids[:,0])).sum()),per_case=np.all(p==ids,axis=1).tolist())

def audit(seed,C,D,n=128):
    K=4;rng=np.random.default_rng(seed);old=codes(rng,K,C,D);extra=codes(rng,K,C//4,D);new=np.concatenate((old,extra),axis=1);N=new.shape[1];assert np.array_equal(old,new[:,:C])
    cal=generate(rng,old,192,.1,.25);threshold=qualify(old,cal[0],cal[2]);ids,z,cue=generate(rng,old,n,.1,.25)
    p0=np.prod(old[np.arange(K)[None,:],ids],axis=1);p1=np.prod(new[np.arange(K)[None,:],ids],axis=1);assert np.array_equal(p0,p1)
    # Expanded source observations independently calibrate role0 confidence;
    # candidate codebook never learned from held queries.
    newcal=generate(rng,new,192,.1,.25);new_threshold=qualify(new,newcal[0],newcal[2])
    fresh_ids=[];fresh_z=[];fresh_cue=[]
    while len(fresh_ids)<n:
        a,b,c=generate(rng,new,n,.1,.25);sel=np.any(a>=C,axis=1)
        fresh_ids.extend(a[sel]);fresh_z.extend(b[sel]);fresh_cue.extend(c[sel])
    a,b,c=map(lambda x:np.asarray(x[:n]),(fresh_ids,fresh_z,fresh_cue));reduced=max(3,3*int((24*C/N)//3))
    before=measure(old,ids,z,cue,threshold,seed+63,24);after=measure(new,ids,z,cue,new_threshold,seed+63,reduced);full=measure(new,ids,z,cue,new_threshold,seed+63,24);novel=measure(new,a,b,c,new_threshold,seed+63,reduced);novel_full=measure(new,a,b,c,new_threshold,seed+63,24)
    return dict(seed=seed,C0=C,C1=N,D=D,n=n,old_products_exact=n,old_codewords_exact=K*C,old_budget=before['dots'],new_matched_budget=after['dots'],new_full_budget=full['dots'],old=before,old_after_matched=after,old_after_full=full,new_matched=novel,new_full=novel_full,old_matched_lost=sum(a and not b for a,b in zip(before['per_case'],after['per_case'])),old_matched_gained=sum(b and not a for a,b in zip(before['per_case'],after['per_case'])),bytes_before=old.nbytes,bytes_after=new.nbytes,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11633,11639,11641,11647):
        for C,D in ((16,512),(32,1024)):
            x=audit(seed,C,D);rows.append(x);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,C,D,x['old']['exact'],x['old_after_matched']['exact'],x['new_matched']['exact'],flush=True)
