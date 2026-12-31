import argparse,json,time,dataclasses
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from ..y230.acquire import Candidate,select
from .adaptive import learn
SEEDS=(10427,10429,10433,10453)


def pool(rng,u,role,mat,cluster,n=192,noise=.025):
    out=[]
    for i in range(n):
        a=rng.normal(size=8)
        if rng.random()<cluster:a[3:]*=.035
        a/=np.linalg.norm(a);c=rng.normal(size=u.shape[0]);c-=u@(u.T@c);c/=np.linalg.norm(c);x=u@a+c
        y=act(x,u,mat)+rng.normal(size=len(x))*noise/np.sqrt(len(x))
        out.append(Pair('ctx',role,f'pool-{role}-g{i}',f'pool-{role}-s{i}',0,x,y))
    return out


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for cluster in (0.,.55,.85):
                for noise in (.01,.025,.05):
                    rng=np.random.default_rng(seed+width+int(cluster*1000)+int(noise*1e6));u=np.linalg.qr(rng.normal(size=(width,8)))[0]
                    theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};poolset={};val={};cand={}
                    for role in ('A','B'):
                        r=rng.normal(size=(8,8));r*=.35/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                        poolset[role]=pool(rng,u,role,truth[role],cluster,noise=noise)
                        cand[role]=tuple(Candidate(p.source,p.group,p.x) for p in poolset[role])
                        val[role]=tuple(pairs(rng,u,truth[role],'ctx',role,f'val-{role}-{i}',32,noise=noise) for i in range(4))
                    held=[sample(rng,u) for _ in range(48)]
                    for mode in ('random40','D40','D64','adaptive'):
                        m=Memory(theta);hist=[];start=time.perf_counter_ns()
                        for j,role in enumerate(('A','B')):
                            if mode=='adaptive':
                                c,h=learn(m,'ctx',role,cand[role],poolset[role],val[role],seed=seed+j*177)
                                hist.append(dict(pool_condition=c,history=[{**dataclasses.asdict(v),'proxy':v.proxy if np.isfinite(v.proxy) else None} for v in h]))
                            else:
                                b=64 if mode=='D64' else 40;s=select(theta,cand[role],b,'random' if mode=='random40' else 'D',seed=seed+j*177)
                                for idx in s.indices:assert m.acquire(poolset[role][idx])
                                cert=m.certify('ctx',role,val[role][-1]);hist.append(dict(budget=b,passed=bool(cert and cert.passed),condition=s.condition))
                        elapsed=(time.perf_counter_ns()-start)/1e6
                        outcomes=[]
                        for n in (1,2,8):
                            roles=tuple('AB'[i%2] for i in range(n));accepted=good=wrong=0;err=[]
                            for x in held:
                                t=x
                                for role in roles:t=act(t,u,truth[role])
                                pred=m.compose(x,'ctx',roles)[-1].vector
                                if pred is None:continue
                                accepted+=1;e=float(np.sum((pred-t)**2)/max(np.sum((t-x)**2),1e-12));err.append(e);good+=e<1e-3;wrong+=e>=1e-3
                            outcomes.append(dict(length=n,n=48,correct=int(good),wrong=int(wrong),refused=48-accepted,mean_relative=float(np.mean(err)) if err else None))
                        rows.append(dict(seed=seed,width=width,cluster=cluster,noise=noise,mode=mode,budget=sum(len(m.active('ctx',r)) for r in ('A','B')),ms=elapsed,hist=hist,accounting=m.accounting(),outcomes=outcomes))
                print(seed,width,cluster,flush=True)
    return dict(scope='adaptive evidence budget from source-disjoint input signals and separate calibration cohorts; synthetic actual residual M, no native claim',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
