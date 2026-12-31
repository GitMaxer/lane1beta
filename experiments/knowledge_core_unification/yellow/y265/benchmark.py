import json
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.test_multifacet import fixture,packet
from ..y264.forest import read_graph
from ..y264.benchmark import oracle
from .junction import interval,read_junction

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    rows=[];scale=[]
    for seed in (21551,21553,21557):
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
                    for kind in ('ring','clique_chain'):
                        e0=set((i,i+1) for i in range(n-1))
                        if kind=='ring':e0.add((0,n-1))
                        else:e0.update(combinations(range(min(4,n)),2))
                        edges=tuple((i,k,tuple(map(float,rng.uniform(-1,1,9)))) for i,k in sorted(e0));u=((0,tuple(map(float,rng.uniform(-1,1,3)))),)
                        a,at=timed(lambda:read_junction(c,raw,v,p,path,labels,edges,u,width=width,seed=seed))
                        b=read_graph(c,raw,v,p,path,labels,edges,u,width=width,seed=seed)
                        x,xt=timed(lambda:oracle(j,labels,edges,u));err=float(np.max(abs(np.array(a.interval)-x)))
                        assert a.exact and err<1e-8
                        rows.append(dict(seed=seed,width=width,n=n,path=path,kind=kind,max_abs_delta=err,
                                         local_cells=max(r.cells for r in a.branches),max_bag=max(r.max_bag for r in a.branches),
                                         max_gap=max(r.gap for r in a.branches),junction_ms=at,full_oracle_ms=xt,
                                         local_relaxation_excess=(b.interval[1]-b.interval[0])-(a.interval[1]-a.interval[0])))
            assert c.digest()==gen;print(seed,width,flush=True)
        for n in (8,16,32,64):
            p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n))
            edges=tuple((i,i+1,tuple(map(float,rng.uniform(-1,1,9)))) for i in range(n-1))+((0,n-1,tuple(map(float,rng.uniform(-1,1,9)))),)
            a,t=timed(lambda:interval(p,edges));assert a.exact;scale.append(dict(seed=seed,n=n,cells=a.cells,max_bag=a.max_bag,ms=t,would_be_tensor_cells=str(3**n)))
    return dict(scope='actual same-owner graph decomposition and verified clique-tree LP; full global sparse LP independent oracle',rows=rows,scale=scale)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
