"""Finite group sensitivity on clustered coherent source errors, actual frozen-Theta M."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,orthogonal,sample,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .group import GroupPlan
from .test_group import direct

def run(seed,width,n,cluster):
    rng=np.random.default_rng(seed+width+n);r=8
    u=np.linalg.qr(rng.normal(size=(width,r)))[0]
    t=learn_theta(width,r,pairs(rng,u,orthogonal(rng,r),'basis','r','basis',48))
    m=Memory(t);cohorts={};randoms={}
    for role in ('A','B'):
        rot=orthogonal(rng,r);coh=[];other=[]
        for i,p in enumerate(pairs(rng,u,rot,'c',role,'fit'+role,n,noise=.025)):
            if i<16:
                a=p.x@u
                # Known cohort in the scenario, unrelated to held answers.
                a=cluster*np.eye(r)[0]+(1-cluster)*a
                x=p.x+(a-p.x@u)@u.T
                y=act(x,u,rot)+(.08*u[:,1])
                p=Pair(p.context,p.role,p.group,p.source,p.revision,x,y)
            pin=m.acquire(p);assert pin
            (coh if i<16 else other).append(pin)
        c=m.certify('c',role,pairs(rng,u,rot,'c',role,'val'+role,32,noise=.025))
        if c is None or not c.passed:return dict(seed=seed,width=width,n=n,cluster=cluster,admitted=False)
        cohorts[role]=tuple(coh);randoms[role]=tuple(other)
    scenarios=[];labels=[]
    for size in (2,4,8,16):
        for role in ('A','B'):
            scenarios.extend((cohorts[role][:size],tuple(map(str,rng.choice(randoms[role],size=size,replace=False)))))
            labels.extend((('cohort',role,size),('random',role,size)))
        scenarios.extend((cohorts['A'][:size]+cohorts['B'][:size],tuple(map(str,rng.choice(randoms['A'],size=size,replace=False)))+tuple(map(str,rng.choice(randoms['B'],size=size,replace=False)))))
        labels.extend((('cohort','AB',2*size),('random','AB',2*size)))
    q=[sample(rng,u) for _ in range(24)]
    p=GroupPlan.compile(m,'c',('A','B'),tuple(scenarios));path=('A','B','A','A','B','A','B','B')
    x,y=p.sensitivity(q,path);z=direct(m,q,path,p);np.testing.assert_allclose(x,z,rtol=1e-8,atol=2e-13,equal_nan=True)
    rows=[]
    for i,(kind,role,n_sources) in enumerate(labels):
        if not p.valid[i]:
            rows.append(dict(kind=kind,role=role,n=n_sources,valid=False));continue
        rel=np.abs(x[i]-y[i])/np.maximum(x[i],1e-15)
        rows.append(dict(kind=kind,role=role,n=n_sources,valid=True,mean_true=float(x[i].mean()),mean_additive=float(y[i].mean()),
            mean_relative_error=float(rel.mean()),under_half=int((y[i]<.5*x[i]).sum()),over_double=int((y[i]>2*x[i]).sum()),
            max_abs_delta=float(np.max(np.abs(x[i]-z[i]))),count=len(q),mode=p.modes[i]))
    return dict(seed=seed,width=width,n=n,cluster=cluster,admitted=True,rows=rows)

def main(path):
    out=[]
    for seed in (21171,21173,21179):
        for width in (256,512):
            for n in (48,128):
                for cluster in (0.,.9):
                    out.append(run(seed,width,n,cluster))
                    print(seed,width,n,cluster,out[-1]['admitted'],flush=True)
    Path(path).write_text(json.dumps(dict(scope='detached synthetic joint source scenarios; no factual confidence',panels=out),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    import sys
    main(sys.argv[1])
