"""Adaptive resolution of a role-bound memory: immutable 512D prefix,
optional additional 512D evidence. Calibrated cheap read, escalate ambiguity.
Compare full fixed and equally many random escalations. Detached math, no
native ticks; count scalar products by actual read dimension.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wave22_resonator import codes,generate,qualify,solve
from .wave22_resonator_hybrid import exact_shortlist

def cheap(B,z,cue,threshold,seed):
    K,C,D=B.shape;n=len(z);base,_,used,q,top=solve(B,z,cue,threshold,'resonator',seed,steps=9);mu=[];pred=[];cost=used
    budget=24*K*C
    for i,idx in enumerate(base):
        states=B[np.arange(K),idx];left=budget-18*K*C-K*C;arity=K-int(q[i]);width=max(1,min(C,int(left**(1/arity))))
        while width**arity>left:width-=1
        lists=[]
        for m in range(K):
            s=(z[i]*np.prod(states[[j for j in range(K)if j!=m]],axis=0))@B[m].T
            if m==0 and q[i]:lists.append([int(top[i])]);continue
            shortlist=np.argsort(s)[-width:].tolist()
            if int(idx[m])not in shortlist:shortlist[0]=int(idx[m])
            lists.append(shortlist)
        p,g,num=exact_shortlist(B,z[i],lists);pred.append(p);mu.append(g);cost+=K*C+num
    assert cost<=n*budget
    return np.asarray(pred),np.asarray(mu),cost

def audit(seed,C,noise,aux,n=192):
    K=4;D=1024;rng=np.random.default_rng(seed);full=codes(rng,K,C,D);prefix=full[:,:,:512].copy();assert np.array_equal(prefix,full[:,:,:512])
    cal=generate(rng,full,256,noise,aux);ids,z,cue=generate(rng,full,n,noise,aux);a=qualify(prefix,cal[0],cal[2][:,:512]);b=qualify(full,cal[0],cal[2])
    pc,mc,ccost=cheap(prefix,cal[1][:,:512],cal[2][:,:512],a,seed+63);truth=np.all(pc==cal[0],axis=1);threshold=None
    for t in (0.,.025,.05,.075,.1,.15,.2,.3):
        q=mc>=t
        if q.sum()>=16 and truth[q].mean()>=.95:threshold=t;break
    # Lock route using independent CAL, including exploration comparison.
    cf,_,cfull,_,_=solve(full,cal[1],cal[2],b,'resonator',seed+63,steps=24)
    ctake=np.ones(len(pc),bool)if threshold is None else mc<threshold
    ca=np.where(ctake[:,None],cf,pc);delta=np.all(ca==cal[0],axis=1).astype(float)-np.all(cf==cal[0],axis=1).astype(float)
    cal_lower=float(delta.mean()-1.96*delta.std(ddof=1)/np.sqrt(len(delta)))
    cal_cost=(ccost*512+int(ctake.sum())*(cfull//len(pc))*1024)/(cfull*1024)
    selected='adaptive'if cal_cost<=.9 and cal_lower>=-.05 else 'full'
    p,m,cheap_cost=cheap(prefix,z[:,:512],cue[:,:512],a,seed+63)
    f,_,full_cost,_,_=solve(full,z,cue,b,'resonator',seed+63,steps=24)
    fixed12,_,fixed12_cost,_,_=solve(full,z,cue,b,'resonator',seed+63,steps=12)
    take=np.ones(n,bool)if threshold is None else m<threshold
    out=np.where(take[:,None],f,p)
    rand=np.zeros(n,bool);rand[rng.permutation(n)[:int(take.sum())]]=True;sham=np.where(rand[:,None],f,p)
    actual=cheap_cost*512+int(take.sum())*(full_cost//n)*1024
    return dict(seed=seed,C=C,n=n,noise=noise,aux_noise=aux,threshold=threshold,prefix_exact=int(np.all(p==ids,axis=1).sum()),full_exact=int(np.all(f==ids,axis=1).sum()),fixed12_exact=int(np.all(fixed12==ids,axis=1).sum()),adaptive_exact=int(np.all(out==ids,axis=1).sum()),random_matched_exact=int(np.all(sham==ids,axis=1).sum()),prefix_accepted=int((~take).sum()),prefix_accepted_correct=int(np.sum((~take)&np.all(p==ids,axis=1))),escalated=int(take.sum()),adaptive_scalar_products=int(actual),fixed_full_scalar_products=int(full_cost*1024),fixed12_scalar_products=int(fixed12_cost*1024),prefix_scalar_products=int(cheap_cost*512),native_ticks_added=0,cal_cost_ratio=cal_cost,cal_accuracy_lower=cal_lower,selected=selected,selected_correct=int(np.all((out if selected=='adaptive'else f)==ids,axis=1).sum()),selected_scalar_products=int(actual if selected=='adaptive'else full_cost*1024))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11671,11677,11681,11689):
        for C,noise,aux in ((16,.08,.28),(32,.15,.28)):
            r=audit(seed,C,noise,aux);rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,C,r['adaptive_exact'],r['full_exact'],r['random_matched_exact'],round(r['adaptive_scalar_products']/r['fixed_full_scalar_products'],3),flush=True)
