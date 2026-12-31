"""Fresh actual ExperienceCore 3/4-facet events vs independently built IPM oracle."""
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from .test_multifacet import fixture,packet
from .multifacet import read_bounds

def reference(j,labels,event):
    n=len(labels);states=tuple(product(range(3),repeat=n));c=np.array(event,float);lo=hi=0.
    factors=dict(j.factorized)
    for branch in j.source.frame.branches:
        p=tuple(np.array(dict(branch.components)[k]) for k in labels)
        F=tuple(i for i,k in enumerate(labels) if branch.dependence=='independent' and k in factors.get(branch.identity,()))
        soft={i for i,v in enumerate(p) if np.count_nonzero(v>1e-12)>1}
        if len(soft)<=1 or soft<=set(F):
            a=b=float(sum(c[i]*np.prod([p[j][s[j]] for j in range(n)]) for i,s in enumerate(states)))
        else:
            A=[];rhs=[]
            for i in range(n):
                for v in range(3):A.append([int(s[i]==v) for s in states]);rhs.append(p[i][v])
            if len(F)>=2:
                for v in product(range(3),repeat=len(F)):
                    A.append([int(tuple(s[i] for i in F)==v) for s in states]);rhs.append(np.prod([p[i][x] for i,x in zip(F,v,strict=True)]))
            x=linprog(c,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm')
            y=linprog(-c,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs-ipm')
            assert x.success and y.success;a=x.fun;b=-y.fun
        lo+=branch.mass*a;hi+=branch.mass*b
    return lo,hi

def run():
    rows=[]
    for seed in (21461,21463,21467):
        rng=np.random.default_rng(seed)
        for width in (256,512):
            w,c,v,p,maps,axes=fixture(seed);q=w.queries['held-0'];gen=c.digest()
            for n in (3,4):
                aa=axes[:n];states=tuple(product(range(3),repeat=n))
                ev=(tuple(sum(s)%2==0 for s in states),tuple(all(j==0 for j in s) for s in states),
                    (True,)*len(states),(False,)*len(states))+tuple(tuple(bool(x) for x in rng.integers(0,2,len(states))) for _ in range(12))
                for path in PATHS:
                    labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
                    for kind in ('unknown','partial_independent','independent','mixed'):
                        raw=packet(q,aa,((MIX,)*n,(P,)*n) if kind=='mixed' else ((MIX,)*n,),ind=kind in ('partial_independent','independent'),mass=(.3,.7) if kind=='mixed' else None)
                        if kind=='partial_independent':
                            doc=decode(raw)
                            for k in aa[2:]:doc['cue64'][k]=.5
                            raw=encode(doc)
                        j=c.read_alternatives(raw,v,p,path,width=width,seed=seed)
                        r=read_bounds(c,raw,v,p,path,labels,ev,width=width,seed=seed)
                        assert r.status=='bounded_inferred_candidate',(kind,r.status)
                        e=np.array([reference(j,labels,x) for x in ev]);a=np.asarray(r.intervals)
                        err=float(np.max(abs(a-e)));assert err<1e-8
                        rows.append(dict(seed=seed,width=width,n=n,path=path,kind=kind,events=len(ev),max_abs_delta=err,
                                         max_gap=r.max_gap,nonpoint=int(np.count_nonzero(a[:,1]-a[:,0]>1e-8)),
                                         mean_width=float(np.mean(a[:,1]-a[:,0]))))
            assert c.digest()==gen
            for g in ('red','blue'):
                c.revise((report('obs-held-0',g,'held-0',{k:P for k in axes},3),),expected_digest=c.digest())
            raw=packet(q,axes[:3],((P,)*3,(Q,)*3));labels=tuple(LABELS[k] for k in target(dict(zip(axes[:3],(P,)*3)),PATHS[0],maps))
            a=read_bounds(c,raw,v,p,PATHS[0],labels,((True,)*27,),width=width,seed=seed)
            assert a.status=='alternative_refused' and not a.intervals
            print(seed,width,'PASS',flush=True)
    return dict(scope='actual same-owner 3/4-facet unknown joint envelope, certified transport dual and independent IPM',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
