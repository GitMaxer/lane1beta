import argparse,json,dataclasses,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .robust_fit import RobustMemory
SEEDS=(10831,10837,10847,10853,10859,10861)


def observations(rng,u,role,mat,alt,kind,prefix,n):
    out=[]
    for i in range(n):
        x=sample(rng,u);a=x@u;y=act(x,u,mat)
        sd=.025 if kind!='hetero' else .004+.055*abs(a[0])
        if kind=='hetero':err=.6*sd*rng.normal()*u[:,0]+.8*sd*rng.normal(size=len(x))/np.sqrt(len(x))
        else:err=sd*rng.normal(size=len(x))/np.sqrt(len(x))
        if kind=='gross' and i%10==0:
            v=rng.normal(size=8);err+=.12*(v/np.linalg.norm(v))@u.T
        if kind=='conflict' and i%4==0:y=act(x,u,alt)
        out.append(Pair('ctx',role,f'{prefix}-g{i}',f'{prefix}-s{i}',0,x,y+err))
    return out


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for kind in ('isotropic','hetero','gross','conflict'):
                rng=np.random.default_rng(seed+width+('isotropic','hetero','gross','conflict').index(kind)*8321);u=np.linalg.qr(rng.normal(size=(width,8)))[0];theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};trained={};val={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.35/np.linalg.norm(r,2);truth[role]=np.eye(8)+r;alt=np.eye(8)-.8*orthogonal(rng,8)
                    trained[role]=observations(rng,u,role,truth[role],alt,kind,'fit-'+role,40)
                    val[role]=observations(rng,u,role,truth[role],alt,kind,'val-'+role,32)
                held=[sample(rng,u) for _ in range(48)]
                for mode in ('stock','robust'):
                    m=Memory(theta) if mode=='stock' else RobustMemory(theta);cert=[];start=time.perf_counter_ns()
                    for role in ('A','B'):
                        for p in trained[role]:assert m.acquire(p)
                        c=m.certify('ctx',role,val[role]);cert.append(bool(c and c.passed))
                    cost=(time.perf_counter_ns()-start)/1e6
                    results=[]
                    for n in (1,2,8):
                        roles=tuple('AB'[i%2] for i in range(n));good=wrong=refused=0;err=[]
                        for x in held:
                            true=x
                            for role in roles:true=act(true,u,truth[role])
                            pred=m.compose(x,'ctx',roles)[-1].vector
                            if pred is None:refused+=1;continue
                            e=float(np.sum((pred-true)**2)/max(np.sum((true-x)**2),1e-12));err.append(e);good+=e<1e-3;wrong+=e>=1e-3
                        results.append(dict(length=n,n=48,correct=int(good),wrong=int(wrong),refused=refused,mean_relative=float(np.mean(err)) if err else None))
                    info={k[1]:dataclasses.asdict(v) if v else None for k,v in m.fit_info.items()} if mode=='robust' else {}
                    rows.append(dict(seed=seed,width=width,kind=kind,mode=mode,admitted=sum(cert),cost_ms=cost,info=info,outcomes=results,accounting=m.accounting()))
                print(seed,width,kind,flush=True)
    return dict(scope='actual original admission gates on synthetic externally supplied noisy or mixed paired observations; never factual promotion',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
