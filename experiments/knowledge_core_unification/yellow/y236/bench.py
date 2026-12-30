import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta
from ..y230.acquire import Candidate
from ..y230.bench import pool
from .goal import choose
SEEDS=(10913,10937,10939,10949,10957,10973)


def evaluate(m,xs,path,truth,u,context):
    good=wrong=refused=0;err=[];abs_err=[]
    for x in xs:
        y=x
        for k in path:y=act(y,u,truth[k])
        p=m.compose(x,context,path)[-1].vector
        if p is None:refused+=1;continue
        e=float(np.sum((p-y)**2)/max(np.sum((y-x)**2),1e-12));err.append(e);abs_err.append(float(np.linalg.norm(p-y)));good+=e<1e-3;wrong+=e>=1e-3
    return dict(correct=int(good),wrong=int(wrong),refused=refused,mean_relative=float(np.mean(err)) if err else None,mean_absolute=float(np.mean(abs_err)) if err else None)


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for cluster in (False,True):
                rng=np.random.default_rng(seed+width+int(cluster)*8123);u=np.linalg.qr(rng.normal(size=(width,8)))[0];theta=learn_theta(width,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48,noise=.001));truth={};initial={};v0={};v1={};poolset={};cand={}
                for role in ('A','B'):
                    r=rng.normal(size=(8,8));r*=.3/np.linalg.norm(r,2);truth[role]=np.eye(8)+r
                    initial[role]=pairs(rng,u,truth[role],'ctx',role,'initial-'+role,24,noise=.025)
                    v0[role]=pairs(rng,u,truth[role],'ctx',role,'val0-'+role,32,noise=.025)
                    v1[role]=pairs(rng,u,truth[role],'ctx',role,'val1-'+role,32,noise=.025)
                    poolset[role]=pool(rng,u,role,truth[role],cluster,n=96,noise=.025);cand[role]=tuple(Candidate(p.source,p.group,p.x) for p in poolset[role])
                truth['C']=orthogonal(rng,8);protect=pairs(rng,u,truth['C'],'other','C','other-fit',24,noise=.025);protect_val=pairs(rng,u,truth['C'],'other','C','other-val',32,noise=.025)
                probes=[sample(rng,u) for _ in range(32)];held=[sample(rng,u) for _ in range(64)]
                for primary in (('A','A','A','A'),('A','A','B','A')):
                    queries=tuple((x,primary) for x in probes)
                    for mode in ('frozen','random_equal','D_equal','D_global','goal'):
                        m=Memory(theta)
                        for role in ('A','B'):
                            for p in initial[role]:assert m.acquire(p)
                            assert m.certify('ctx',role,v0[role]).passed
                        for p in protect:assert m.acquire(p)
                        assert m.certify('other','C',protect_val).passed
                        px=held[0];old=m.read(px,'other','C');before_pins={k:m.memory_pin('ctx',k) for k in ('A','B')};allocation=();prior=after=None;selected=();cost=0.
                        if mode!='frozen':
                            t=time.perf_counter_ns();d=choose(m,'ctx',cand,queries,16,mode,seed=seed);cost=(time.perf_counter_ns()-t)/1e6;prior=d.prior;after=d.predicted_after;allocation=d.allocation;selected=d.selected
                            for role,i in d.selected:assert m.acquire(poolset[role][i])
                            for role,n in d.allocation:
                                if n:m.certify('ctx',role,v1[role])
                                else:assert m.memory_pin('ctx',role)==before_pins[role]
                        new=m.read(px,'other','C');assert old.memory_pin==new.memory_pin and np.array_equal(old.vector,new.vector) and theta.pin==m.theta.pin
                        target=evaluate(m,held,primary,truth,u,'ctx');other=evaluate(m,held,('B','B','B','B'),truth,u,'ctx');general=evaluate(m,held,('A','B','A','B'),truth,u,'ctx')
                        rows.append(dict(seed=seed,width=width,cluster=cluster,primary=''.join(primary),mode=mode,target=target,other=other,general=general,allocation=dict(allocation),prior=prior,expected_after=after,planning_ms=cost,selected=list(selected),protected_exact=True,fit_budget=sum(len(m.active('ctx',k)) for k in ('A','B'))))
                print(seed,width,cluster,flush=True)
    return dict(scope='goal-sensitive unlabeled acquisition across actual qualified residual programs; synthetic held independent outputs, not native or factual',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
