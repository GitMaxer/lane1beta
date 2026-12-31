import json
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.test_multifacet import fixture,packet
from .forest import interval,read_graph

def oracle(j,labels,edges,unary):
    n=len(labels);states=np.array(tuple(product(range(3),repeat=n)),int)
    A=csr_matrix(np.vstack([(states[:,i]==v) for i in range(n) for v in range(3)]).astype(float));cost=np.zeros(len(states))
    for i,k,c in edges:cost+=np.array(c).reshape(3,3)[states[:,i],states[:,k]]
    for i,c in unary:cost+=np.array(c)[states[:,i]]
    lower=upper=0.
    for branch in j.source.frame.branches:
        p=tuple(np.array(dict(branch.components)[k]) for k in labels);rhs=np.concatenate(p)
        x=linprog(cost,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm');y=linprog(-cost,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm')
        assert x.success and y.success
        lower+=branch.mass*x.fun;upper+=branch.mass*(-y.fun)
    return lower,upper

def run():
    rows=[];scale=[]
    for seed in (21521,21523,21527):
        rng=np.random.default_rng(seed)
        for width in (256,512):
            w,c,v,p,maps,_=fixture(seed);axes=FACETS
            for g in ('red','blue'):
                c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
            gen=c.digest();q=w.queries['held-0']
            for n in (3,4,8):
                aa=axes[:n]
                for path in PATHS[:2]:
                    labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
                    raw=packet(q,aa,((MIX,)*n,(P,)*n),mass=(.3,.7));j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                    edges=tuple((i,i+1,tuple(map(float,rng.uniform(-1,1,9)))) for i in range(n-1));unary=((0,tuple(map(float,rng.uniform(-1,1,3)))),)
                    for kind,e in (('forest',edges),('cycle',edges+((0,n-1,tuple(map(float,rng.uniform(-1,1,9)))),))):
                        a=read_graph(c,raw,v,p,path,labels,e,unary,width=width,seed=seed)
                        x=oracle(j,labels,e,unary);delta=float(np.max(abs(np.array(a.interval)-x)))
                        assert a.exact==(kind=='forest')
                        if a.exact:assert delta<1e-10
                        else:assert a.interval[0]<=x[0]+1e-10 and a.interval[1]>=x[1]-1e-10
                        rows.append(dict(seed=seed,width=width,n=n,path=path,kind=kind,exact=a.exact,
                                         bound=a.interval,oracle=x,max_abs_delta=delta,
                                         excess_width=(a.interval[1]-a.interval[0])-(x[1]-x[0])))
            assert c.digest()==gen;print(seed,width,flush=True)
        for n in (8,16,32,64):
            p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n));edges=tuple((i,i+1,tuple(map(float,rng.uniform(-1,1,9)))) for i in range(n-1));times=[]
            for _ in range(3):
                t=perf_counter();a=interval(p,edges);times.append((perf_counter()-t)*1e3)
                assert a[2]
            scale.append(dict(seed=seed,n=n,median_ms=median(times),would_be_tensor_cells=str(3**n)))
    return dict(scope='actual same-owner tree additive graph cost sharp, cycles conservative relaxation, no factual authority',rows=rows,scale=scale)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
