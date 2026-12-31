import json
from itertools import product
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.test_multifacet import fixture,packet
from ..y262.rectangle import read_rectangles
from .conditional_rectangle import read_conditional,conditional
from .test_conditional import oracle

def branches(j,labels):
    factors=dict(j.factorized)
    return tuple((b.mass,tuple(np.array(dict(b.components)[k]) for k in labels),tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))) for b in j.source.frame.branches)
def run():
    rows=[];scale=[]
    for seed in (21501,21503,21507):
        rng=np.random.default_rng(seed)
        for width in (256,512):
            w,c,v,p,maps,_=fixture(seed);axes=FACETS
            for g in ('red','blue'):
                c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
            gen=c.digest();q=w.queries['held-0']
            for n in (3,4,8):
                aa=axes[:n]
                for path in PATHS:
                    labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
                    raw=packet(q,aa,((MIX,)*n,(P,)*n),mass=(.3,.7));j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                    req=tuple((tuple(map(int,rng.integers(1,8,n))),tuple(map(int,rng.integers(3,8,n))),bool(i%2)) for i in range(12))
                    req+=(((1,)*n,(7,)*n,False),((7,)*n,(7,)*n,False),((1,)*n,(0,)*n,False),((7,)*n,(7,)*n,True))
                    r=read_conditional(c,raw,v,p,path,labels,req,width=width,seed=seed);assert r.status=='conditional_candidate'
                    br=branches(j,labels);err=0.;refused=0;point=0;checks=0
                    if n<=4:
                        for (e,g,neg),a in zip(req,r.results,strict=True):
                            sup,x=oracle(br,e,g,neg)
                            err=max(err,float(np.max(abs(np.array(a.condition_mass)-sup))))
                            if x is None:assert a.interval is None;refused+=1
                            else:
                                err=max(err,float(np.max(abs(np.array(a.interval)-x))));point+=int(x[1]-x[0]<=1e-10)
                            checks+=1
                    else:
                        # Independent exact unconditional Y262 comparison; complement identities.
                        b=read_rectangles(c,raw,v,p,path,labels,tuple((e,neg) for e,g,neg in req[-4:] if g==(7,)*n),width=width,seed=seed)
                        matched=[x.interval for x,(e,g,neg) in zip(r.results[-4:],req[-4:],strict=True) if g==(7,)*n]
                        np.testing.assert_allclose(matched,b.results,atol=2e-12,rtol=0.)
                        for (e,g,neg),a in zip(req,r.results,strict=True):
                            other=conditional(br,e,g,not neg)
                            if a.interval is None:assert other.interval is None;refused+=1
                            else:np.testing.assert_allclose(a.interval,(1-other.interval[1],1-other.interval[0]),atol=2e-12,rtol=0.);point+=int(a.interval[1]-a.interval[0]<=1e-10)
                        checks=3
                    assert err<1e-10
                    rows.append(dict(seed=seed,width=width,n=n,path=path,requests=len(req),independent_checks=checks,
                                     refused=refused,point=point,max_abs_delta=err))
            assert c.digest()==gen;print(seed,width,flush=True)
        for n in (8,16,32,64):
            p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n));g=(7,)*n;e=tuple(map(int,rng.integers(1,8,n)))
            a=conditional(((1.,p,tuple(range(0,n,2))),),e,g);assert a.interval is not None
            scale.append(dict(seed=seed,n=n,point=a.interval[0]==a.interval[1],interval=a.interval,condition_mass=a.condition_mass))
    return dict(scope='actual bounded 3/4/8 Cartesian conditional events; 3/4 independent fractional LP, 8 unconditional and complement, 64 algebraic',rows=rows,scale=scale)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
