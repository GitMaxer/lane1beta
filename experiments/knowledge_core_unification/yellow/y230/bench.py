import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .acquire import Candidate,select
SEEDS=(10313,10321,10331,10333,10337,10343)


def pool(rng,u,role,mat,cluster,n=160,noise=.025):
    out=[]
    for i in range(n):
        a=rng.normal(size=8)
        if cluster and rng.random()<.85:a[3:]*=.035
        a/=np.linalg.norm(a)
        c=rng.normal(size=u.shape[0]);c-=u@(u.T@c);c/=np.linalg.norm(c);x=u@a+c
        y=act(x,u,mat)+rng.normal(size=len(x))*noise/np.sqrt(len(x))
        out.append(Pair('ctx',role,f'pool-{role}-g{i}',f'pool-{role}-s{i}',0,x,y))
    return out


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for cluster in (False,True):
                rng=np.random.default_rng(seed+width+int(cluster)*8123);u=np.linalg.qr(rng.normal(size=(width,8)))[0]
                theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};poolset={};val={};cand={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.35/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                    poolset[role]=pool(rng,u,role,truth[role],cluster)
                    cand[role]=tuple(Candidate(p.source,p.group,p.x) for p in poolset[role])
                    val[role]=pairs(rng,u,truth[role],'ctx',role,'val-'+role,32,noise=.025)
                held=[sample(rng,u) for _ in range(48)]
                for budget in (16,24,40):
                    for mode in ('random','D','A'):
                        m=Memory(theta);sel=[];start=time.perf_counter_ns()
                        for j,role in enumerate(('A','B')):
                            s=select(theta,cand[role],budget,mode,seed=seed+j*177);sel.append(s)
                            for i in s.indices:assert m.acquire(poolset[role][i])
                        selection_ms=(time.perf_counter_ns()-start)/1e6
                        cert=[m.certify('ctx',role,val[role]) for role in ('A','B')]
                        admitted=sum(bool(c and c.passed) for c in cert)
                        results=[]
                        for n in (1,2,8):
                            roles=tuple('AB'[i%2] for i in range(n));accepted=good=wrong=0;err=[];abs_err=[]
                            for x in held:
                                t=x
                                for role in roles:t=act(t,u,truth[role])
                                pred=m.compose(x,'ctx',roles)[-1].vector
                                if pred is None:continue
                                accepted+=1;e=float(np.sum((pred-t)**2)/max(np.sum((t-x)**2),1e-12));err.append(e);abs_err.append(float(np.linalg.norm(pred-t)))
                                good+=e<1e-3;wrong+=e>=1e-3
                            results.append(dict(length=n,n=len(held),accepted=accepted,correct=int(good),wrong=int(wrong),refused=len(held)-accepted,mean_relative=float(np.mean(err)) if err else None,mean_absolute=float(np.mean(abs_err)) if abs_err else None))
                        rows.append(dict(seed=seed,width=width,cluster=cluster,budget=budget,mode=mode,admitted=admitted,
                            min_eigenvalue=float(np.mean([s.min_eigenvalue for s in sel])),condition=float(np.mean([s.condition for s in sel])),
                            logdet=float(np.mean([s.logdet for s in sel])),trace_inverse=float(np.mean([s.trace_inverse for s in sel])),selection_acquisition_ms=selection_ms,
                            actual_memory=m.accounting(),outcomes=results,selected={r:list(s.indices) for r,s in zip(('A','B'),sel,strict=True)}))
                print(seed,width,cluster,flush=True)
    return dict(scope='source-disjoint synthetic controlled candidate acquisition on actual Wave15A M with frozen Theta; not native learning',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
