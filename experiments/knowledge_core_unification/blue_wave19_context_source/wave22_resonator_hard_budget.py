"""Hard work budget for adaptive role resolution, including shifted input.
Calibration-only route, no held labels. Abstain on unresolved cases once
budget is exhausted rather than silently exceed fixed full-resolution work.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wave22_resonator import codes,generate,qualify,solve
from .wave22_resonator_resolution import cheap

def calibrate(B,cal,seed):
    P=B[:,:,:512].copy();a=qualify(P,cal[0],cal[2][:,:512]);b=qualify(B,cal[0],cal[2])
    pc,mc,ccost=cheap(P,cal[1][:,:512],cal[2][:,:512],a,seed+63);truth=np.all(pc==cal[0],axis=1);threshold=None
    for t in (0.,.025,.05,.075,.1,.15,.2,.3):
        q=mc>=t
        if q.sum()>=16 and truth[q].mean()>=.95:threshold=t;break
    cf,_,cfull,_,_=solve(B,cal[1],cal[2],b,'resonator',seed+63,steps=24);need=np.ones(len(pc),bool)if threshold is None else mc<threshold
    ca=np.where(need[:,None],cf,pc);delta=np.all(ca==cal[0],axis=1).astype(float)-np.all(cf==cal[0],axis=1).astype(float)
    lower=delta.mean()-1.96*delta.std(ddof=1)/np.sqrt(len(delta));ratio=(ccost*512+need.sum()*(cfull//len(pc))*1024)/(cfull*1024)
    return dict(prefix_aux=a,full_aux=b,margin=threshold,route='adaptive'if ratio<=.9 and lower>=-.05 else 'full',cal_cost=float(ratio),cal_lower=float(lower))

def audit(seed,regime,n=192):
    rng=np.random.default_rng(seed);K,C,D=4,16,1024;B=codes(rng,K,C,D);cal=generate(rng,B,256,.08,.28);policy=calibrate(B,cal,seed)
    noise,aux={'matched':(.08,.28),'shifted':(.18,.42),'severe':(.35,.48)}[regime]
    ids,z,cue=generate(rng,B,n,noise,aux);f,_,fc,_,_=solve(B,z,cue,policy['full_aux'],'resonator',seed+63,steps=24);budget=fc*D;per=fc//n*D
    res=dict(seed=seed,regime=regime,route=policy['route'],cal_cost=policy['cal_cost'],cal_lower=policy['cal_lower'],n=n,full_correct=int(np.all(f==ids,axis=1).sum()),full_budget=budget)
    if policy['route']=='full':return dict(res,selected_correct=res['full_correct'],selected_cost=budget,unconstrained_correct=res['full_correct'],unconstrained_cost=budget,abstained=0,escalated=n)
    p,m,pc=cheap(B[:,:,:512],z[:,:512],cue[:,:512],policy['prefix_aux'],seed+63);need=np.ones(n,bool)if policy['margin']is None else m<policy['margin']
    uncertain=np.flatnonzero(need);order=uncertain[np.argsort(m[uncertain],kind='stable')]
    allowance=max(0,(budget-pc*512)//per);take=order[:allowance];notake=order[allowance:]
    hard=p.copy();hard[take]=f[take];hard[notake]=-1
    cost=pc*512+len(take)*per;assert cost<=budget
    uncon=np.where(need[:,None],f,p);uncon_cost=pc*512+len(uncertain)*per
    return dict(res,selected_correct=int(np.all(hard==ids,axis=1).sum()),selected_cost=int(cost),unconstrained_correct=int(np.all(uncon==ids,axis=1).sum()),unconstrained_cost=int(uncon_cost),abstained=len(notake),escalated=len(take),prefix_accepted=int((~need).sum()),prefix_accepted_correct=int(np.sum((~need)&np.all(p==ids,axis=1))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11693,11699,11717,11731):
        for regime in ('matched','shifted'):
            r=audit(seed,regime);rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,regime,r['selected_correct'],r['full_correct'],r['abstained'],round(r['selected_cost']/r['full_budget'],3),round(r['unconstrained_cost']/r['full_budget'],3),flush=True)
