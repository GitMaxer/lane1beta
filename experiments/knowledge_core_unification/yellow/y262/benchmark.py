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
from ..y261.multifacet import read_bounds
from ..y261.test_multifacet import fixture,packet
from .rectangle import rectangle,read_rectangles
from .test_rectangle import mask_event

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def reference8(j,labels,requests):
    states=np.array(list(product(range(3),repeat=8)),int)
    A=csr_matrix(np.vstack([(states[:,i]==v) for i in range(8) for v in range(3)]).astype(float))
    out=[]
    for masks,negate in requests:
        mask=np.all(((np.array(masks)[None,:]>>states)&1)>0,axis=1);cost=(~mask if negate else mask).astype(float)
        lo=hi=0.
        for b in j.source.frame.branches:
            p=tuple(np.array(dict(b.components)[k]) for k in labels);rhs=np.concatenate(p)
            a=linprog(cost,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm')
            z=linprog(-cost,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm')
            assert a.success and z.success
            lo+=b.mass*a.fun;hi+=b.mass*(-z.fun)
        out.append((lo,hi))
    return out
def run():
    rows=[];scale=[]
    for seed in (21481,21483,21487):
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
                    req=tuple((tuple(map(int,rng.integers(1,8,n))),bool(i%2)) for i in range(16))
                    raw=packet(q,aa,((MIX,)*n,(P,)*n),mass=(.3,.7))
                    a,at=timed(lambda:read_rectangles(c,raw,v,p,path,labels,req,width=width,seed=seed));assert a.status=='bounded_inferred_candidate'
                    if n<=4:
                        b,bt=timed(lambda:read_bounds(c,raw,v,p,path,labels,tuple(mask_event(*r) for r in req),width=width,seed=seed))
                        ref=np.array(b.intervals);actual=np.array(a.results);count=len(req)
                    else:
                        j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                        ref,bt=timed(lambda:reference8(j,labels,req[:2]));ref=np.array(ref);actual=np.array(a.results[:2]);count=2
                    err=float(np.max(abs(actual-ref)));assert err<1e-8
                    rows.append(dict(seed=seed,width=width,n=n,path=path,events=len(req),checks=count,max_abs_delta=err,
                                     rectangle_ms=at,reference_ms=bt,reference_events=count))
            assert c.digest()==gen;print(seed,width,flush=True)
        for n in (8,16,32,64):
            p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n));m=tuple(map(int,rng.integers(1,8,n)))
            times=[]
            for _ in range(10):
                a,t=timed(lambda:rectangle(p,m,tuple(range(0,n,2))));times.append(t)
                b=rectangle(p,m,tuple(range(0,n,2)),True);np.testing.assert_allclose(a,(1-b[1],1-b[0]),atol=1e-12)
            scale.append(dict(seed=seed,n=n,ms=median(times),would_be_tensor_cells=str(3**n)))
    return dict(scope='actual same-owner Cartesian queries and independent explicit 8D LP checks; bounded no 3^n production tensor',rows=rows,scale=scale)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
