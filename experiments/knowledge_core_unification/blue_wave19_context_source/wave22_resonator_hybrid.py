"""Resonator shortlist followed by exact verification under fixed dot budget.
Fresh seeds only; derive shortlists from bound vector, then validate joint
candidate products. Independent noisy role cue used equally. Confidence
threshold chosen on CAL, HELD blind. Detached model, not native readout.
"""
import argparse,itertools,json,time,math
from pathlib import Path
import numpy as np
from .wave22_resonator import codes,generate,qualify,auxiliary,solve
from .wave22_resonator_controls import pair_search

def exact_shortlist(B,z,lists):
    K=B.shape[0];combos=np.asarray(list(itertools.product(*lists)),dtype=int)
    prod=np.prod(B[np.arange(K)[None,:],combos],axis=1);s=z@prod.T
    order=np.argsort(s);best=order[-1];gap=float(s[best]-s[order[-2]])/B.shape[2]if len(order)>1 else 0.
    return combos[best],gap,len(combos)

def hybrid(B,z,cue,threshold,seed):
    K,C,D=B.shape;n=len(z);base,g,used,qualified,top=solve(B,z,cue,threshold,'resonator',seed,steps=18);budget=48*K*C
    p=[];margins=[];counts=[];cost=used
    for i,idx in enumerate(base):
        states=B[np.arange(K),idx];left=budget-36*K*C-K*C
        # Max uniform shortlist under remaining exact search budget; if role0
        # independently qualifies, spend remaining search on other factors.
        arity=K-int(qualified[i]);width=max(1,min(C,int(left**(1/arity))))
        while width**arity>left:width-=1
        lists=[]
        for m in range(K):
            s=(z[i]*np.prod(states[[j for j in range(K)if j!=m]],axis=0))@B[m].T
            if m==0 and qualified[i]:lists.append([int(top[i])]);continue
            shortlist=np.argsort(s)[-width:].tolist()
            if int(idx[m])not in shortlist:shortlist[0]=int(idx[m])
            lists.append(shortlist)
        r,margin,ncombo=exact_shortlist(B,z[i],lists);p.append(r);margins.append(margin);counts.append(ncombo);cost+=K*C+ncombo
    assert cost<=n*budget
    return np.asarray(p),np.asarray(margins),cost,np.asarray(counts)

def anchored_exact(B,z,cue,threshold):
    K,C,D=B.shape;n=len(z);budget=48*K*C;top,q,sense=auxiliary(B,cue,threshold);p=[];cost=0;available=0
    for i in range(n):
        remainder=C**(K-1);nanchor=1 if q[i] else min(C,budget//remainder)
        if nanchor<1 or remainder*nanchor>budget:
            p.append(np.full(K,-1));continue
        ids=[int(top[i])]if q[i]else np.argsort(sense[i])[-nanchor:].tolist()
        r,_,c=exact_shortlist(B,z[i],[ids]+[range(C)]*(K-1));p.append(r);cost+=c;available+=1
    return np.asarray(p),cost,available

def evaluate(seed,K,C,D,noise,aux,n=96):
    rng=np.random.default_rng(seed);B=codes(rng,K,C,D);cal=generate(rng,B,192,noise,aux);th=qualify(B,cal[0],cal[2]);ids,z,cue=generate(rng,B,n,noise,aux)
    # Choose confidence threshold only on independent known source CAL.
    cp,cm,_,_=hybrid(B,cal[1],cal[2],th,seed+63);good=np.all(cp==cal[0],axis=1);conf=None
    for t in (0.,.025,.05,.075,.1,.15,.2,.3):
        q=cm>=t
        if q.sum()>=16 and good[q].mean()>=.95:conf=t;break
    models={}
    def stat(name,p,cost,t):
        models[name]=dict(exact=int(np.all(p==ids,axis=1).sum()),factors=int((p==ids).sum()),dot_products=int(cost),seconds=float(time.perf_counter()-t))
    t=time.perf_counter();p,_,cost,_,_=solve(B,z,cue,th,'resonator',seed+63);stat('resonator',p,cost,t)
    t=time.perf_counter();p,cost=pair_search(B,z,cue,th,seed+63);stat('paired_coordinate',p,cost,t)
    t=time.perf_counter();p,cost,available=anchored_exact(B,z,cue,th);stat('anchored_exact',p,cost,t);models['anchored_exact']['available']=available
    t=time.perf_counter();p,margin,cost,counts=hybrid(B,z,cue,th,seed+63);stat('verified_resonator',p,cost,t)
    ok=np.zeros(n,bool)if conf is None else margin>=conf
    models['verified_resonator'].update(cal_margin=conf,accepted=int(ok.sum()),accepted_correct=int(np.sum(ok&np.all(p==ids,axis=1))),mean_candidate_products=float(counts.mean()))
    return dict(seed=seed,K=K,C=C,D=D,noise=noise,aux_noise=aux,n=n,models=models)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11621,11623,11627,11629):
        for K,C,D,noise,aux in ((3,16,256,.15,.22),(4,16,512,.08,.28),(4,32,512,.15,.40),(4,32,1024,.15,.28)):
            r=evaluate(seed,K,C,D,noise,aux);rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,K,C,D,[(m,x['exact'])for m,x in r['models'].items()],flush=True)
