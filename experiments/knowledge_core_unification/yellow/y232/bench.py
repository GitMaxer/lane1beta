import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta
from ..y230.acquire import Candidate,select
from ..y230.bench import pool
from .uncertainty import UncertaintyPlan,propagate
SEEDS=(10531,10559,10567)


def run():
    rows=[];mc=[]
    for seed in SEEDS:
        for width in (256,512):
            for cluster in (False,True):
                rng=np.random.default_rng(seed+width+int(cluster)*8123);u=np.linalg.qr(rng.normal(size=(width,8)))[0];theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};pools={};vals={};cal={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.35/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                    pools[role]=pool(rng,u,role,truth[role],cluster,noise=.025)
                    vals[role]=pairs(rng,u,truth[role],'ctx',role,'val-'+role,32,noise=.025)
                    cal[role]=pairs(rng,u,truth[role],'ctx',role,'uncal-'+role,64,noise=.025)
                held=[sample(rng,u) for _ in range(48)]
                for mode in ('random','D'):
                    m=Memory(theta)
                    for j,role in enumerate(('A','B')):
                        c=tuple(Candidate(p.source,p.group,p.x) for p in pools[role]);s=select(theta,c,24,mode,seed=seed+j*177)
                        for i in s.indices:assert m.acquire(pools[role][i])
                        m.certify('ctx',role,vals[role])
                    for n,pattern in ((1,'AB'),(2,'AB'),(4,'AB'),(4,'AA'),(8,'AB'),(8,'AA'),(16,'AB'),(16,'AA')):
                        roles=tuple(pattern[i%2] for i in range(n));p=UncertaintyPlan.compile(m,'ctx',roles,cal)
                        if p is None:
                            rows.append(dict(seed=seed,width=width,cluster=cluster,mode=mode,length=n,pattern=pattern,status='unqualified',n=48,points=[]));continue
                        points=[];t0=time.perf_counter_ns()
                        for q in held:
                            r=p.evaluate(q)
                            if r.status!='inferred':continue
                            y=q
                            for role in roles:y=act(y,u,truth[role])
                            error=float(np.sum((r.prediction-y)**2)/max(np.sum((y-q)**2),1e-12))
                            points.append(dict(error=error,shared=r.shared_score,independent=r.independent_score,calibrated=r.calibrated_score))
                        ms=(time.perf_counter_ns()-t0)/1e6
                        rows.append(dict(seed=seed,width=width,cluster=cluster,mode=mode,length=n,pattern=pattern,status='evaluated',n=48,points=points,ms=ms,scale=list(p.scales)))
                        # Internal model covariance check: same sampled R reused along the entire path.
                        if n==8 and pattern=='AA' and mode=='D':
                            q=held[0];a=q@m.theta.basis;key=tuple(dict.fromkeys(roles));maps={k:c.matrix for k,c in zip(key,p.certs,strict=True)};covs=dict(zip(key,p.covs,strict=True));end,S,I=propagate(a,p.K,maps,roles,covs)
                            rgen=np.random.default_rng(seed+width+int(cluster)*727);samples=[]
                            for _ in range(256):
                                perturb={}
                                for k,(P,Sigma) in covs.items():
                                    L=np.linalg.cholesky(P+1e-15*np.eye(len(P)));V=np.linalg.cholesky(Sigma+1e-15*np.eye(len(Sigma)))
                                    perturb[k]=maps[k]+L@rgen.normal(size=P.shape)@V.T
                                out=a.copy()
                                for role in roles:out=(np.eye(len(a))+p.K@perturb[role].T)@out
                                samples.append(out)
                            empirical=np.cov(np.stack(samples),rowvar=False);mc.append(dict(seed=seed,width=width,cluster=cluster,shared=float(np.trace(p.Ki@S)),independent=float(np.trace(p.Ki@I)),empirical=float(np.trace(p.Ki@empirical))))
                print(seed,width,cluster,flush=True)
    return dict(scope='first-order model uncertainty on held synthetic actual mutable residual M; no guarantee of future coverage/factual truth',rows=rows,mc=mc)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
