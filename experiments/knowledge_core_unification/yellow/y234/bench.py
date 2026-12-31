import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from ..y230.acquire import Candidate,select
from .robust import RobustPlan
SEEDS=(10711,10723,10729,10733)


def observations(rng,u,role,mat,bias,kind,prefix,n,cluster=False):
    out=[]
    for i in range(n):
        a=rng.normal(size=8)
        if cluster and rng.random()<.65:a[3:]*=.05
        a/=np.linalg.norm(a);c=rng.normal(size=u.shape[0]);c-=u@(u.T@c);c/=np.linalg.norm(c);x=u@a+c
        y=act(x,u,mat)
        sd=.025 if kind in ('isotropic','biased') else .004+.055*abs(a[0])
        if kind=='hetero':err=.6*sd*rng.normal()*u[:,0]+.8*sd*rng.normal(size=len(x))/np.sqrt(len(x))
        else:err=sd*rng.normal(size=len(x))/np.sqrt(len(x))
        if kind=='biased':err+=a@bias@u.T
        y=y+err
        out.append(Pair('ctx',role,f'{prefix}-g{i}',f'{prefix}-s{i}',0,x,y))
    return out


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for kind in ('isotropic','hetero','biased'):
                rng=np.random.default_rng(seed+width+('isotropic','hetero','biased').index(kind)*8321);u=np.linalg.qr(rng.normal(size=(width,8)))[0];theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};pools={};vals={};cal={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.35/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                    bias=rng.normal(size=(8,8));bias*=.06/np.linalg.norm(bias,2)
                    pools[role]=observations(rng,u,role,truth[role],bias,kind,'pool-'+role,160,True)
                    vals[role]=observations(rng,u,role,truth[role],bias,kind,'val-'+role,32)
                    cal[role]=observations(rng,u,role,truth[role],bias,kind,'uncal-'+role,64)
                held=[sample(rng,u) for _ in range(48)]
                for mode in ('random','D'):
                    m=Memory(theta)
                    for j,role in enumerate(('A','B')):
                        c=tuple(Candidate(p.source,p.group,p.x) for p in pools[role]);s=select(theta,c,24,mode,seed=seed+j*177)
                        for i in s.indices:assert m.acquire(pools[role][i])
                        m.certify('ctx',role,vals[role])
                    for n,pattern in ((1,'AB'),(2,'AB'),(4,'AB'),(4,'AA'),(8,'AB'),(8,'AA')):
                        roles=tuple(pattern[i%2] for i in range(n));p=RobustPlan.compile(m,'ctx',roles,cal);points=[]
                        if p is not None:
                            for q in held:
                                r=p.evaluate(q)
                                if r.original.prediction is None:continue
                                true=q
                                for role in roles:true=act(true,u,truth[role])
                                error=float(np.sum((r.original.prediction-true)**2)/max(np.sum((true-q)**2),1e-12))
                                points.append(dict(error=error,shared=r.original.shared_score,calibrated=r.original.calibrated_score,hc3=r.robust_score,hc3_scaled=r.scaled_score))
                        rows.append(dict(seed=seed,width=width,kind=kind,mode=mode,length=n,pattern=pattern,n=48,points=points))
                print(seed,width,kind,flush=True)
    return dict(scope='synthetic heteroskedastic and source-wide bias stress, actual learned residual M; statistical risk heuristic only',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
